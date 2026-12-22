use anyhow::{anyhow, Result};
use rand::{
    rngs::{SmallRng, StdRng},
    Rng, SeedableRng,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::{Mutex, OnceLock};
use tig_challenges::energy_arbitrage::*;
use tig_challenges::energy_arbitrage::constants::{
    DELTA_T, EPS_FLOW, ETA_CHARGE, ETA_DISCHARGE, KAPPA_DEG, KAPPA_TX,
};

const EPS: f64 = 1e-12;

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}

#[inline(always)]
fn fuel_remaining() -> u64 {
    unsafe { core::ptr::read_volatile(core::ptr::addr_of!(__fuel_remaining)) }
}

use super::wide::dot_seq;
mod conditional_market {
// The public market multiplies the day-ahead energy price by the random shock.
// Network opportunity costs are additive. Paired feasible pilot clearings
// estimate how much of the local Gaussian price innovation survives congestion.
use std::{cell::RefCell, collections::HashMap, rc::Rc};
use tig_challenges::energy_arbitrage::{Battery, Challenge};

pub(super) struct PriceCurve {
    daily: Vec<f64>,
    slope: Vec<f64>,
    mode: usize,
}

type Key = (usize, u64);
type Curves = HashMap<Key, Rc<PriceCurve>>;
thread_local! { static CURVES: RefCell<Curves> = RefCell::new(HashMap::new()); }
fn key(b: &Battery) -> Key { (b.node, b.capacity_mwh.to_bits()) }

impl PriceCurve {
    #[inline]
    pub(super) fn price(&self, t: usize, center: f64, multiplier: f64, jump: bool) -> f64 {
        let da = self.daily[t];
        let residual = (multiplier - 1.0) * da;
        if jump {
            let release = if self.mode >= 3 {0.50 * (da-center).max(0.0)} else {0.0};
            center + residual + release
        } else {
            center + residual * (1.0 + self.slope[t])
        }
    }
}

pub(super) fn get(battery: &Battery, steps: usize) -> Option<Rc<PriceCurve>> {
    CURVES.with(|table| table.borrow().get(&key(battery)).filter(|r|r.daily.len()==steps).cloned())
}

pub(super) fn prepare(ch: &Challenge, mode: usize) {
    CURVES.with(|cell| {
        let mut table=cell.borrow_mut(); table.clear();
        for b in &ch.batteries {
            let daily=ch.market.day_ahead_prices.iter().map(|row|row[b.node]).collect();
            table.insert(key(b),Rc::new(PriceCurve{ daily, slope:vec![0.0;ch.num_steps],mode }));
        }
    });
}

pub(super) struct PilotPairs {
    first: Vec<Vec<Option<(f64, f64)>>>,
    moments: Vec<Vec<[f64;2]>>,
}

impl PilotPairs {
    pub(super) fn new(batteries: usize, steps: usize) -> Self {
        Self {first:vec![vec![None;steps];batteries],moments:vec![vec![[0.0;2];steps];batteries]}
    }
    pub(super) fn observe(&mut self, ch:&Challenge, t:usize, path:usize, prices:&[f64], duals:&[[f64;3]]) {
        if path>1 || duals.len()!=ch.batteries.len() {return;}
        for (i,b) in ch.batteries.iter().enumerate() {
            let daily=ch.market.day_ahead_prices[t][b.node];
            let scale=(daily.abs()*ch.market.params.volatility).max(1.0);
            let price=prices[b.node];let dual=duals[i][0];
            if (price-daily).abs()>3.25*scale {continue;}
            if path==0 {self.first[i][t]=Some((price,dual));continue;}
            if let Some((prior,previous_dual))=self.first[i][t] {
                let x=(price-prior)/scale;
                let y=((dual-previous_dual)/scale).clamp(-6.0,6.0);
                self.moments[i][t]=[x*x,x*y];
            }
        }
    }
    pub(super) fn finish(&self,ch:&Challenge) {
        CURVES.with(|cell|{
            let mut table=cell.borrow_mut();
            for (i,b) in ch.batteries.iter().enumerate() {
                let Some(curve)=table.get_mut(&key(b)).and_then(Rc::get_mut) else { continue; };
                let widths=[12,6];
                let width=widths[usize::from(curve.mode==3)];
                let n=ch.num_steps;let mut sum=[0.0;2];
                let mut left=0;let mut right=0;
                for t in 0..n {
                    while right<(t+width+1).min(n) {
                        for k in 0..2 {sum[k]+=self.moments[i][right][k];}
                        right+=1;
                    }
                    while left<t.saturating_sub(width) {
                        for k in 0..2 {sum[k]-=self.moments[i][left][k];}
                        left+=1;
                    }
                    let slope=(sum[1]/(sum[0]+8.0)).clamp(-0.90,0.45);
                    curve.slope[t]=slope;
                }
            }
        });
    }
}
}

mod pilot_distill {
//! A first-pilot-conditioned model of the genuine second congestion pilot.
use super::{Battery, Challenge};

const FEATURE_COUNT: usize = 28;
const HIDDEN: usize = 12;
const SCALE: f64 = 16.0;

const INPUT: [[f32; FEATURE_COUNT]; HIDDEN] = [
    [1.0643624701e-02_f32, 7.1675047278e-02_f32, -7.8602063656e-01_f32, 4.2308202386e-01_f32, 4.8087424040e-01_f32, 8.9922972023e-02_f32, -5.0339497626e-02_f32, -1.2142001390e+00_f32, 1.2751539052e-01_f32, 6.4156925678e-01_f32, 2.0246952772e-01_f32, 5.7917243242e-01_f32, 1.7122294009e-01_f32, 6.2729525566e-01_f32, 1.4803406596e-01_f32, -1.0274708271e+00_f32, -1.0723358393e+00_f32, -1.5481659770e-01_f32, -3.1036105752e-01_f32, -6.9713912904e-02_f32, -2.7168059349e-01_f32, 4.8023378849e-01_f32, -1.2660588324e-01_f32, 3.1371423602e-01_f32, 1.2335963547e-01_f32, 3.7621563673e-01_f32, -3.6939480901e-01_f32, 7.0921542573e-38_f32],
    [4.1256597638e-01_f32, 8.1119227409e-01_f32, -8.7748438120e-01_f32, -3.6153014749e-02_f32, -5.9797894210e-03_f32, 8.5949636996e-02_f32, 2.1335823461e-02_f32, -4.8249700665e-01_f32, 9.9270567298e-02_f32, 4.6928495169e-01_f32, 2.7412006259e-01_f32, 4.9510520697e-01_f32, -1.3591847420e+00_f32, 7.8003841639e-01_f32, -9.8119348288e-02_f32, -6.7220818996e-01_f32, -5.8304488659e-01_f32, -8.0860815942e-02_f32, -1.6806249321e-01_f32, -1.0806705803e-01_f32, -2.3216006160e-01_f32, 2.9939371347e-01_f32, -4.6503689140e-02_f32, 2.4322912097e-01_f32, 6.4676538110e-02_f32, 3.5346034169e-01_f32, -1.1127708107e-01_f32, 6.4896288761e-37_f32],
    [1.7734378576e-01_f32, 1.3488221169e-01_f32, -8.7658599019e-02_f32, -4.3976223469e-01_f32, 1.0645766743e-02_f32, -9.1490894556e-02_f32, 2.8592526913e-01_f32, -2.2373923659e-01_f32, -3.6456719041e-01_f32, -6.1587452888e-01_f32, -3.0705022812e-01_f32, -7.2449249029e-01_f32, 2.0351214409e+00_f32, 5.1782530546e-01_f32, -2.7851259336e-02_f32, 3.9197498560e-01_f32, 3.6379992962e-01_f32, -1.3517137617e-02_f32, 7.6660360210e-03_f32, 2.9774475843e-02_f32, 2.9715236276e-02_f32, 1.2448354065e-01_f32, 4.0638916194e-02_f32, 1.3089033775e-02_f32, 2.7323134243e-02_f32, 9.5428213477e-02_f32, -3.3634901047e-02_f32, 1.2235502001e-38_f32],
    [-9.1629916430e-01_f32, -3.1380298734e-01_f32, -2.1721315384e-01_f32, 2.0810915530e-01_f32, 3.4630233049e-01_f32, 7.7226078138e-03_f32, 5.2167888731e-02_f32, -2.4346077442e-01_f32, 6.2543028593e-01_f32, 5.0097626448e-01_f32, -3.8302138448e-01_f32, 5.2766308188e-02_f32, 6.9142138958e-01_f32, 3.2373556495e-01_f32, -7.9564285278e-01_f32, 4.1408854723e-01_f32, 4.4385987520e-01_f32, 8.8455207646e-02_f32, -7.7789671719e-02_f32, 6.2661893666e-02_f32, -1.0022602975e-01_f32, 8.2258246839e-02_f32, -1.3111282885e-01_f32, -9.4656618312e-03_f32, 3.8504786789e-02_f32, 3.4798271954e-02_f32, -1.4655435085e-01_f32, 5.6968159077e-37_f32],
    [2.2815646231e-01_f32, 2.4436335266e-01_f32, -2.9025775194e-01_f32, 1.1093772016e-02_f32, 2.5195434690e-02_f32, -1.4996615052e-01_f32, -4.5663949847e-01_f32, -1.8951411545e-01_f32, -3.2499739528e-01_f32, -2.9791995883e-01_f32, -2.4055267870e-01_f32, -2.4945452809e-01_f32, 1.8077545166e+00_f32, 3.5337907076e-01_f32, -2.0562909544e-01_f32, -9.5518738031e-02_f32, -1.0801845044e-01_f32, -5.5559454486e-03_f32, 2.0080806687e-02_f32, -2.9111031443e-02_f32, 1.3622720726e-02_f32, 1.0324278474e-01_f32, 2.7047686279e-02_f32, 3.3171534538e-02_f32, 1.4237150550e-02_f32, 4.0963578224e-01_f32, 2.9223960638e-01_f32, -1.2150222900e-37_f32],
    [-4.4371661544e-01_f32, -1.1487657577e-01_f32, 7.2292111814e-02_f32, -4.5729078352e-02_f32, -1.3973160088e-01_f32, 5.1726423204e-02_f32, 1.5035595000e-01_f32, -1.0361059010e-01_f32, 2.7063928545e-02_f32, 3.7844575942e-02_f32, -4.4852584600e-01_f32, -2.0585799217e-01_f32, 2.4694552422e+00_f32, 3.5906088352e-01_f32, -1.5692420304e-02_f32, 2.6984906197e-01_f32, 2.3160997033e-01_f32, 5.4620560259e-02_f32, 1.0573803633e-01_f32, 4.8317268491e-02_f32, 7.2791360319e-02_f32, 1.3678899966e-02_f32, 2.5352785364e-02_f32, -1.0945799761e-02_f32, 8.7416153401e-03_f32, -2.7444681153e-02_f32, 1.3158023357e-03_f32, -4.5940124013e-37_f32],
    [-1.9583272934e-01_f32, 8.1516003609e-01_f32, 7.6887971163e-01_f32, 6.4182199538e-02_f32, 3.1252659857e-02_f32, -3.5719448328e-01_f32, -8.4532159567e-01_f32, -1.5024217963e-01_f32, 9.2035613954e-02_f32, -8.6085535586e-02_f32, 9.7763374448e-02_f32, -1.0423841327e-01_f32, 2.8414323926e-01_f32, 5.3273075819e-01_f32, 1.2796528339e+00_f32, -1.9085907936e+00_f32, -2.2655599117e+00_f32, -9.8765209317e-02_f32, 1.3284449279e-01_f32, -2.2765949368e-02_f32, 2.9716306925e-01_f32, 9.2436954379e-02_f32, -1.6470413655e-02_f32, -2.6427682489e-02_f32, 7.2428591549e-02_f32, -6.0604397207e-02_f32, 2.1746910643e-03_f32, 4.0970133144e-37_f32],
    [6.1461263895e-01_f32, -2.5906524062e-01_f32, -2.0941045880e-01_f32, -1.4273536205e-01_f32, 2.6090208441e-02_f32, 7.7078424394e-02_f32, 3.0729293823e-01_f32, -7.4976015091e-01_f32, -4.1169911623e-01_f32, -2.9820078611e-01_f32, 4.4529569149e-01_f32, 2.3405441642e-01_f32, 1.2272150517e+00_f32, 1.0319242477e+00_f32, -8.5323643684e-01_f32, -4.4484716654e-01_f32, -5.6436228752e-01_f32, -7.5994037092e-02_f32, -1.2728764117e-01_f32, -6.2315102667e-02_f32, -1.2136626244e-01_f32, 1.9058988988e-01_f32, -2.4733918905e-01_f32, 1.4178825915e-01_f32, 1.9065061584e-02_f32, 8.3382457495e-02_f32, -3.6465182900e-01_f32, -4.8720479532e-37_f32],
    [6.4802348614e-01_f32, 3.1930142641e-01_f32, 2.5624781847e-01_f32, -3.2497519255e-01_f32, -3.2780250907e-01_f32, 1.4479054511e-01_f32, 1.4611147344e-01_f32, -2.2960641980e-01_f32, 1.5510118008e-01_f32, -1.6454082727e-01_f32, -9.2190593481e-01_f32, -1.0468505621e+00_f32, 6.6143625975e-01_f32, 7.3793476820e-01_f32, -3.7362673879e-01_f32, 5.7209644001e-04_f32, -2.3487488925e-01_f32, -1.1358597316e-02_f32, -9.4262465835e-02_f32, 4.6266663820e-02_f32, -8.9283280075e-02_f32, -8.0685466528e-02_f32, 8.6373940110e-02_f32, -4.3601267971e-03_f32, 5.4224710912e-02_f32, 1.8890986219e-02_f32, 2.1034808457e-01_f32, -3.2063666197e-37_f32],
    [-1.3891810179e-01_f32, 6.2875337899e-02_f32, -3.3358277869e-04_f32, 1.1363876611e-01_f32, -5.0496060401e-02_f32, 6.4402431250e-02_f32, -7.9612955451e-02_f32, -1.5458723903e-01_f32, 1.3293269277e-01_f32, -5.3631955385e-01_f32, -7.0878279209e-01_f32, -1.0918973684e+00_f32, 1.5781910717e-01_f32, -2.0340919495e-01_f32, -6.6925507784e-01_f32, 3.6383038759e-01_f32, 1.0047909617e-01_f32, 1.2215736508e-01_f32, -1.4891670644e-01_f32, 6.5940953791e-02_f32, -2.5168639421e-01_f32, -4.1984561086e-01_f32, -4.4458240271e-01_f32, -1.4215197414e-02_f32, 8.2920044661e-02_f32, -3.9381906390e-02_f32, 5.7087555528e-02_f32, -1.2322164912e-36_f32],
    [-4.0969327092e-01_f32, -4.4056734443e-01_f32, 9.9977567792e-02_f32, 5.1707055420e-02_f32, 6.0049362481e-02_f32, -1.9507192075e-01_f32, -1.2686993182e-01_f32, 2.3081419989e-02_f32, 4.7213095427e-01_f32, 1.0004953295e-01_f32, -3.7826234102e-01_f32, -5.5756849051e-01_f32, 1.2230374813e+00_f32, 9.6665632725e-01_f32, 4.1154077649e-01_f32, -8.5285764933e-01_f32, -1.1386952400e+00_f32, -1.2454734743e-01_f32, 6.9708548486e-02_f32, -4.7810271382e-02_f32, 1.1549064517e-01_f32, 1.1021119356e-01_f32, 3.4490099642e-04_f32, 7.5116887689e-02_f32, 3.3161365427e-03_f32, 2.9252320528e-01_f32, 1.8979066610e-01_f32, -5.4300494859e-37_f32],
    [4.8456594348e-01_f32, -1.0759081841e+00_f32, 6.6054362059e-01_f32, 4.0208539367e-01_f32, 4.9877488613e-01_f32, -1.5981464088e-01_f32, -3.9635714889e-01_f32, -1.3887399435e-01_f32, -2.7907219529e-01_f32, 2.3991094530e-01_f32, 3.9675431326e-03_f32, 2.5545012951e-01_f32, -6.7555242777e-01_f32, 7.9463951290e-02_f32, 1.2942467630e-01_f32, -8.2056903839e-01_f32, -8.9133417606e-01_f32, 7.0033013821e-02_f32, 9.5096647739e-02_f32, 1.1092131585e-01_f32, 1.6617369652e-01_f32, 9.1952122748e-02_f32, 3.2884112000e-01_f32, -1.0290122777e-01_f32, -3.7135977298e-02_f32, -1.5953758359e-01_f32, 9.9743761122e-02_f32, 4.0504978285e-37_f32],
];
const INPUT_BIAS: [f32; HIDDEN] = [9.3110972643e-01_f32, 3.7236821651e-01_f32, -2.1338481903e+00_f32, -5.6517851353e-01_f32, -1.3936843872e+00_f32, -2.4100151062e+00_f32, 4.0312349796e-01_f32, -1.6923874617e-01_f32, -3.8573816419e-01_f32, 2.6649594307e-01_f32, 1.6638822854e-01_f32, 1.5372377634e+00_f32];
const OUTPUT: [f32; HIDDEN] = [-1.4834661782e-01_f32, 1.4273624122e-01_f32, 3.1227120757e-01_f32, 1.8464484811e-01_f32, -5.2102011442e-01_f32, 3.2888239622e-01_f32, -9.2337392271e-02_f32, 1.6900412738e-01_f32, -1.4257445931e-01_f32, 8.9441545308e-02_f32, 1.0054992884e-01_f32, 1.2008972466e-01_f32];
const OUTPUT_BIAS: f32 = -1.1325349659e-01_f32;


const HALF_COEFFICIENTS: [[f64; 6]; 2] = [
    [2.113221931398123e-01, 5.267689499481384e-01, -2.977300205816591e-02, 5.360980867544421e-02, -4.732230312148173e-03, -1.710985505088986e-02],
    [9.452208360270149e-01, 5.287833034236756e-01, -8.588590898077887e-05, 6.365384039321382e-03, -6.529266433980695e-02, 2.328306960900879e-02],
];


#[derive(Clone, Copy, Default)]
struct Observation {
    stock: f32,
    wanted: f32,
    action: f32,
    premium: [f64; 3],
}

pub(super) struct PilotTrace {
    observations: Vec<[Observation; 2]>,
    count: usize,
}

impl PilotTrace {
    pub(super) fn new(challenge: &Challenge) -> Self {
        Self {
            observations: vec![[Observation::default(); 2]; challenge.num_steps * challenge.num_batteries],
            count: challenge.num_batteries,
        }
    }

    pub(super) fn expanding(self, members: &[usize]) -> Self {
        // The trace stores dimensionless fractions and intensive premiums.
        // Every proportional member starts with the same first-round record.
        let observations = self.observations.chunks_exact(self.count)
            .flat_map(|step| members.iter().map(|&member| step[member]))
            .collect();
        Self { observations, count: members.len() }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe(&mut self, t: usize, b: usize, path: usize, battery: &Battery,
                           soc: f64, wanted: f64, action: f64, premium: [f64; 3]) {
        if path >= 2 {
            return;
        }
        let power = battery.power_charge_mw.max(battery.power_discharge_mw).max(1e-8);
        let span = (battery.soc_max_mwh - battery.soc_min_mwh).max(1e-8);
        self.observations[t * self.count + b][path] = Observation {
            stock: ((soc - battery.soc_min_mwh) / span).clamp(0.0, 1.0) as f32,
            wanted: (wanted / power).clamp(-2.0, 2.0) as f32,
            action: (action / power).clamp(-2.0, 2.0) as f32,
            premium,
        };
    }
}

fn scaled(value: f64) -> f32 {
    (value / SCALE).clamp(-6.0, 6.0) as f32
}

struct Features<'a> {
    challenge: &'a Challenge,
    first: &'a [Vec<[f64; 3]>],
    derate: &'a [Vec<[f64; 2]>],
    trace: &'a PilotTrace,
    prices: &'a [Vec<[f64; 2]>],
    market: Vec<[f64; 2]>,
}

impl<'a> Features<'a> {
    fn new(
        challenge: &'a Challenge, first: &'a [Vec<[f64; 3]>], derate: &'a [Vec<[f64; 2]>],
        trace: &'a PilotTrace, prices: &'a [Vec<[f64; 2]>],
    ) -> Self {
        let market = prices.iter().zip(&challenge.market.day_ahead_prices).map(|(p, da)| {
            let mut total = [0.0; 2];
            for battery in &challenge.batteries {
                for k in 0..2 {
                    let node = battery.node;
                    total[k] += (p[node][k] - da[node]).clamp(-3.0 * SCALE, 3.0 * SCALE);
                }
            }
            total.map(|x| x / challenge.num_batteries as f64)
        }).collect();
        Self { challenge, first, derate, trace, prices, market }
    }

    fn row(&self, t: usize, b: usize, side: usize) -> [f32; FEATURE_COUNT] {
        let c = self.challenge;
        let h = c.num_steps;
        let node = c.batteries[b].node;
        let direction = if side == 0 { 1.0 } else { -1.0 };
        let other = 1 - side;
        let p = |t: usize, j: usize| scaled(self.first[t][b][j + 1]);
        let da = |t: usize| c.market.day_ahead_prices[t][node];
        let low = t.saturating_sub(1);
        let high = (t + 1).min(h - 1);
        let last = t.saturating_sub(3);
        let next = (t + 3).min(h - 1);
        let q = self.derate[b][t];
        let mut obs = self.trace.observations[t * self.trace.count + b];
        let mut price = self.prices[t][node];
        let mut market = self.market[t];
        // Stable path ordering makes positive and negative local shocks learnable
        // with one model regardless of their random path number.
        if direction as f64 * (price[1] - price[0]) > 0.0 {
            obs.swap(0, 1);
            price.swap(0, 1);
            market.swap(0, 1);
        }
        [
            direction, p(t, side), p(t, other),
            p(low, side), p(high, side), p(last, side), p(next, side),
            0.5 * (p(low, other) + p(high, other)),
            scaled(da(t) - 50.0),
            scaled(da((t + 4).min(h - 1)) - da(t)),
            scaled(da((t + 12).min(h - 1)) - da(t)),
            scaled(da(t) - da(t.saturating_sub(4))),
            t as f32 / (h - 1) as f32,
            q[1 - side] as f32, q[side] as f32,
            obs[0].stock, obs[1].stock,
            direction * obs[0].action, direction * obs[1].action,
            direction * (obs[0].wanted - obs[0].action),
            direction * (obs[1].wanted - obs[1].action),
            direction * scaled(obs[0].premium[0]), direction * scaled(obs[1].premium[0]),
            direction * scaled(price[0] - da(t) - market[0]),
            direction * scaled(price[1] - da(t) - market[1]),
            direction * scaled(market[0]), direction * scaled(market[1]),
            (c.batteries[b].power_discharge_mw / c.batteries[b].capacity_mwh.max(1e-8)) as f32,
        ]
    }
}

fn predict(features: &[f32; FEATURE_COUNT]) -> f64 {
    let mut answer = OUTPUT_BIAS;
    for (j, weights) in INPUT.iter().enumerate() {
        let mut value = INPUT_BIAS[j];
        for (&x, &w) in features.iter().zip(weights) {
            value += x * w;
        }
        answer += value.max(0.0) * OUTPUT[j];
    }
    (answer as f64).clamp(-4.0, 4.0) * SCALE
}

pub(super) fn substitute(
    challenge: &Challenge, prior: &mut [Vec<[f64; 3]>], derate: &[Vec<[f64; 2]>],
    trace: &PilotTrace, prices: &[Vec<[f64; 2]>], damping: f64, strength: f64,
) {
    let features = Features::new(challenge, prior, derate, trace, prices);
    let mut revised = Vec::with_capacity(challenge.num_steps * challenge.num_batteries);
    for (t, row) in prior.iter().enumerate() {
        for (b, point) in row.iter().enumerate() {
            let mut direction = [0.0; 2];
            for side in 0..2 {
                let estimate = predict(&features.row(t, b, side));
                let original = point[1 + side];
                direction[side] = (original + strength * estimate).max(0.0);
            }
            revised.push([
                damping * point[0] + (1.0 - damping) * (direction[0] - direction[1]),
                damping * point[1] + (1.0 - damping) * direction[0],
                damping * point[2] + (1.0 - damping) * direction[1],
            ]);
        }
    }
    for (row, source) in prior.iter_mut().zip(revised.chunks_exact(challenge.num_batteries)) {
        row.copy_from_slice(source);
    }
}

pub(super) fn complete_pair(
    trace: &PilotTrace, t: usize, path: usize, mode: usize,
    observed: &mut [[f64; 3]],
) {
    for (b, result) in observed.iter_mut().enumerate() {
        let two = trace.observations[t * trace.count + b];
        let previous = two[1 - path].premium;
        let mut missing = previous;
        if mode == 2 {
            let prior = two[path].premium;
            for side in 0..2 {
                let j = side + 1;
                let other = 2 - side;
                let known_change = (result[j] - prior[j]).clamp(-100.0, 100.0);
                let x = [1.0, known_change, previous[j], prior[j], previous[other], prior[other]];
                let change = x.iter().zip(HALF_COEFFICIENTS[side]).map(|(v, w)| v * w)
                    .sum::<f64>().clamp(-30.0, 30.0);
                missing[j] = (missing[j] + change).max(0.0);
            }
            missing[0] = missing[1] - missing[2];
        }
        for j in 0..3 {
            result[j] += missing[j];
        }
    }
}
}

mod pilot_blocks {
use super::*;

const BLOCK: usize = 12;

#[derive(Default)]
struct Calibration {
    sample: usize,
    allowed: bool,
    directional_residual: Vec<[f64; 2]>,
}

#[derive(Default)]
struct PilotStep {
    action: Vec<f64>,
    soc: Vec<f64>,
    premium: Vec<[f64; 3]>,
    stress: f64,
    reservation: Vec<Option<f64>>,
}

pub(super) struct PilotBlocks {
    mode: usize,
    steps: [Vec<PilotStep>; 2],
    fast: [Vec<bool>; 2],
    public_stress: Vec<f64>,
    samples: [Calibration; 2],
}

impl PilotBlocks {
    pub(super) fn new(
        challenge: &Challenge,
        cache: Option<&Mutex<ExogenousFlowCache>>,
        mode: usize,
    ) -> Self {
        let n = challenge.num_steps;
        let public_stress = (0..n).map(|t| {
            let exo = cached_exogenous_flows(challenge, t, &challenge.exogenous_injections[t], cache);
            let (mut stress, mut live) = (0.0, 0);
            for (&flow, &limit) in exo.iter().zip(&challenge.network.flow_limits) {
                if limit > 1e-6 {
                    stress += (flow.abs() / limit - 0.55).max(0.0).min(0.65);
                    live += 1;
                }
            }
            stress * 70.0 / live.max(1) as f64
        }).collect();
        Self {
            mode,
            steps: std::array::from_fn(|_| Vec::with_capacity(n)),
            fast: std::array::from_fn(|_| vec![false; n.div_ceil(BLOCK)]),
            public_stress,
            samples: std::array::from_fn(|_| Calibration::default()),
        }
    }

    pub(super) fn record(
        &mut self,
        path: usize,
        challenge: &Challenge,
        state: &State,
        dps: &[BatteryDP],
        action: &[f64],
        premium: &[[f64; 3]],
    ) {
        let t = state.time_step;
        let (mut sum, mut max) = (0.0, 0.0f64);
        for p in premium {
            let pressure = (p[1] + p[2]).max(0.0);
            sum += pressure.min(200.0);
            max = max.max(pressure.min(200.0));
        }
        let reservation = if self.mode >= 7 {
            challenge.batteries.iter().enumerate().map(|(b, battery)| {
                interior_bid(battery, &dps[b], t, state.socs[b], state.action_bounds[b], action[b])
            }).collect()
        } else {
            Vec::new()
        };
        self.steps[path].push(PilotStep {
            action: action.to_vec(),
            soc: state.socs.clone(),
            premium: premium.to_vec(),
            stress: sum / action.len().max(1) as f64 + 0.04 * max + self.public_stress[t],
            reservation,
        });
    }

    pub(super) fn rank(&mut self) {
        let mut active = 0;
        let mut total = 0;
        for (path, samples) in self.steps.iter().enumerate() {
            let mut scores = Vec::with_capacity(self.fast[path].len());
            for (block, window) in samples.chunks(BLOCK).enumerate() {
                let mut sum = 0.0;
                let mut max: f64 = 0.0;
                for sample in window {
                    sum += sample.stress;
                    max = max.max(sample.stress);
                    active += usize::from(sample.stress > 4.0);
                    total += 1;
                }
                scores.push((sum/window.len() as f64 + 0.45 * max, block));
            }
            scores.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let keep = match self.mode {
                1 | 7 => scores.len().div_ceil(3),
                2 => scores.len().saturating_mul(2).div_ceil(3),
                _ => scores.len(),
            };
            for &(_, block) in &scores[..keep] {
                self.fast[path][block] = true;
            }
        }
        super::block_note(6, active);
        super::block_note(7, total);
    }

    pub(super) fn selected(&self, round: usize, path: usize, t: usize) -> bool {
        if round == 0 {
            self.mode == 4
        } else {
            if self.mode < 5 || self.mode == 7 {
                self.fast[path][t / BLOCK]
            } else {
                let sample = &self.samples[path];
                t % BLOCK != 0 && sample.allowed
                    && self.steps[path][t].stress <= 1.7 * self.steps[path][sample.sample].stress + 4.0
            }
        }
    }

    pub(super) fn observe_second(
        &mut self, path: usize, challenge: &Challenge, t: usize,
        action: &[f64], premium: &[[f64; 3]],
    ) {
        if self.mode < 5 || self.mode == 7 || t % BLOCK != 0 {
            return;
        }
        let original = &self.steps[path][t];
        let sample = &mut self.samples[path];
        sample.sample = t;
        sample.allowed = false;
        sample.directional_residual.clear();
        if premium.len() != original.premium.len() || premium.len() != action.len() {
            return;
        }
        let mut old_pressure = 0.0;
        let mut premium_change = 0.0;
        let mut movement = 0.0;
        let mut available = 0.0;
        for (b, battery) in challenge.batteries.iter().enumerate() {
            let before = original.premium[b];
            let after = premium[b];
            let change = [after[1]-before[1], after[2]-before[2]];
            old_pressure += before[1] + before[2];
            premium_change += change[0].abs() + change[1].abs();
            movement += (action[b] - original.action[b]).abs();
            available += (battery.soc_max_mwh-battery.soc_min_mwh)/DELTA_T;
            sample.directional_residual.push(change);
        }
        let (base, spread, motion) = if self.mode == 5 || self.mode == 8 {(0.8, 0.11, 0.026)} else {(1.7, 0.17, 0.040)};
        sample.allowed = premium_change < base * action.len() as f64 + spread * old_pressure
            && movement < motion * available;
    }

    fn adjusted_premium(&self, path: usize, t: usize, previous: &PilotStep, b: usize) -> [f64; 3] {
        let old = previous.premium.get(b).copied().unwrap_or([0.0; 3]);
        if self.mode < 5 || self.mode == 7 {
            return old;
        }
        let sample = &self.samples[path];
        let change = sample.directional_residual[b];
        let decay = 0.65 - 0.025 * (t - sample.sample) as f64;
        let lower = (old[1] + change[0] * decay).max(0.0);
        let upper = (old[2] + change[1] * decay).max(0.0);
        [lower-upper, lower, upper]
    }

    pub(super) fn dispatch(
        &self,
        round: usize,
        path: usize,
        challenge: &Challenge,
        state: &State,
        dps: &[BatteryDP],
        sens: &[Vec<f64>],
        hp: &Hyperparameters,
        cache: Option<&Mutex<ExogenousFlowCache>>,
        premium: &mut Vec<[f64; 3]>,
    ) -> Option<Vec<f64>> {
        let ref_step = if round == 0 { None } else { self.steps[path].get(state.time_step) };
        if let Some(previous) = ref_step {
            if self.mode <= 2 || self.mode >= 5 {
                let drift: f64 = challenge.batteries.iter().zip(&previous.soc).zip(&state.socs)
                    .map(|((b, &before), &now)| (now-before).abs() / (b.soc_max_mwh-b.soc_min_mwh).max(1e-9))
                    .sum();
                let max_drift = if matches!(self.mode, 1 | 5 | 7 | 8) { 0.11 } else { 0.18 };
                if drift > max_drift * state.socs.len() as f64 {
                    return None;
                }
            }
        }
        let mut anchor = Vec::with_capacity(state.socs.len());
        let mut goal = Vec::with_capacity(state.socs.len());
        let mut quotes = Vec::with_capacity(if self.mode >= 7 { state.socs.len() } else { 0 });
        for (i, ((b, &soc), (&bounds, dp))) in challenge.batteries.iter().zip(&state.socs)
            .zip(state.action_bounds.iter().zip(dps)).enumerate()
        {
            let (old, shadow) = ref_step.map_or((0.0, 0.0), |s| {
                let mut quote = self.adjusted_premium(path, state.time_step, s, i);
                if self.mode >= 7 {
                    let current = interior_bid(b, dp, state.time_step, soc, bounds, s.action[i]);
                    if let (Some(after), Some(before)) = (current, s.reservation[i]) {
                        // Transfer the continuation bid change at a first-pass
                        // interior fill. At a power bound this is an inequality.
                        let change = 0.65 * (after - before).clamp(-8.0, 8.0);
                        quote[0] += change;
                        quote[1] = (quote[1] + change).max(0.0);
                        quote[2] = quote[1] - quote[0];
                        if quote[2] < 0.0 {
                            quote[1] = quote[0].max(0.0);
                            quote[2] = 0.0;
                        }
                    }
                    quotes.push(quote);
                }
                (s.action[i], quote[0])
            });
            anchor.push(old.clamp(bounds.0, bounds.1));
            goal.push(pick_dp_action(dp, b, state.time_step, soc,
                state.rt_prices[b.node] + shadow, bounds, hp));
        }
        let zero = vec![0.0; state.socs.len()];
        let exo = challenge.compute_total_injections(state, &zero);
        let base = cached_exogenous_flows(challenge, state.time_step, &exo, cache);
        let limits = &challenge.network.flow_limits;
        let mut flows: Vec<f64> = if ref_step.is_some() {
            sens.iter().zip(&base).map(|(row, &f)| f + dot_seq(row, &anchor)).collect()
        } else {
            base.clone()
        };
        let headroom = hp.blk_flow_margin.max(1e-8);
        if ref_step.is_some() {
            let anchor_mix = line_fraction(&base, &flows, limits, headroom)?;
            if (self.mode <= 2 || self.mode >= 5) && anchor_mix < 0.78 {
                return None;
            }
            if anchor_mix < 1.0 {
                for x in &mut anchor { *x *= anchor_mix; }
                for (now, &origin) in flows.iter_mut().zip(&base) {
                    *now = origin + (*now - origin) * anchor_mix;
                }
            }
        }
        let goal_flow: Vec<f64> = sens.iter().zip(&base)
            .map(|(row, &f)| f + dot_seq(row, &goal)).collect();
        let mix = line_fraction(&flows, &goal_flow, limits, headroom)?;
        for (p, &start) in goal.iter_mut().zip(&anchor) { *p = start + (*p - start) * mix; }
        clamp_to_bounds(&mut goal, &state.action_bounds);
        if !is_flow_feasible(challenge, state, &goal) {
            return None;
        }
        premium.clear();
        if self.mode >= 7 {
            premium.extend(quotes);
        } else if let Some(previous) = ref_step {
            premium.extend((0..state.socs.len())
                .map(|b| self.adjusted_premium(path, state.time_step, previous, b)));
        }
        Some(goal)
    }
}

fn interior_bid(
    battery: &Battery, dp: &BatteryDP, t: usize, soc: f64,
    bounds: (f64, f64), action: f64,
) -> Option<f64> {
    let sell = action > 0.0;
    let power = if sell { bounds.1 } else { -bounds.0 };
    let used = action.abs();
    if power <= 1e-8 || used < 0.06 * power || used > 0.94 * power {
        return None;
    }
    let s1 = if sell {
        (soc - DELTA_T / ETA_DISCHARGE * power).max(battery.soc_min_mwh)
    } else {
        (soc + ETA_CHARGE * DELTA_T * power).min(battery.soc_max_mwh)
    };
    let width = (s1-soc).abs();
    if width <= 1e-9 {
        return None;
    }
    let dv = (dp_eval_future(dp, t+1, s1)-dp_eval_future(dp,t+1,soc)) / (s1-soc);
    if !dv.is_finite() {
        return None;
    }
    if sell { Some(KAPPA_TX + dv.max(0.0) / ETA_DISCHARGE) }
    else { Some(dv.max(0.0) * ETA_CHARGE - KAPPA_TX) }
}

fn line_fraction(from: &[f64], to: &[f64], limits: &[f64], margin: f64) -> Option<f64> {
    let mut lower: f64 = 0.0;
    let mut upper: f64 = 1.0;
    for ((&a, &b), &limit) in from.iter().zip(to).zip(limits) {
        let limit = (limit - margin).max(0.0);
        let change = b - a;
        if !limit.is_finite() || !a.is_finite() || !change.is_finite() {
            return None;
        }
        if change.abs() <= 1e-12 {
            if a.abs() > limit + 1e-9 { return None; }
            continue;
        }
        let lo = (-limit - a) / change;
        let hi = (limit - a) / change;
        lower = lower.max(lo.min(hi));
        upper = upper.min(lo.max(hi));
    }
    if upper < lower { None } else { Some(upper) }
}
}

mod pilot_fleet {
use super::*;

pub(super) struct PilotFleet {
    pub compact: Challenge,
    pub sens: Vec<Vec<f64>>,
    member: Vec<usize>,
    groups: Vec<Vec<usize>>,
    share: Vec<f64>,
    virtual_groups: Vec<usize>,
    cache: Mutex<ExogenousFlowCache>,
}

pub(super) fn is_compact(ch: &Challenge) -> bool {
    ch.network.num_nodes > 150 && ch.network.num_nodes <= 251
        && ch.network.num_lines == 300 && ch.num_steps == 192
        && (1..=100).contains(&ch.num_batteries)
        && ch.network.lines.iter().all(|&(a,b)| a<150 && b<150)
}

fn comparable(a:&Battery,b:&Battery)->bool {
    let close=|x:f64,y:f64|(x-y).abs()<1e-10;
    close(a.efficiency_charge,b.efficiency_charge) && close(a.efficiency_discharge,b.efficiency_discharge)
        && [(a.soc_min_mwh,b.soc_min_mwh),(a.soc_max_mwh,b.soc_max_mwh),
            (a.soc_initial_mwh,b.soc_initial_mwh),(a.power_charge_mw,b.power_charge_mw),
            (a.power_discharge_mw,b.power_discharge_mw)]
            .iter().all(|&(x,y)|close(x/a.capacity_mwh,y/b.capacity_mwh))
}

fn resize_asset(a:&mut Battery,b:&Battery) {
    a.capacity_mwh+=b.capacity_mwh;
    a.power_charge_mw+=b.power_charge_mw;
    a.power_discharge_mw+=b.power_discharge_mw;
    a.soc_min_mwh+=b.soc_min_mwh;
    a.soc_max_mwh+=b.soc_max_mwh;
    a.soc_initial_mwh+=b.soc_initial_mwh;
}

pub(super) fn group_batteries(
    ch:&Challenge,sens:&[Vec<f64>],mode:usize,prices:&[Vec<[f64;2]>],
)->Vec<Vec<usize>> {
    let n=ch.num_batteries;
    let mut groups: Vec<Vec<usize>>=Vec::new();
    for (i,b) in ch.batteries.iter().enumerate() {
        if let Some(g)=groups.iter_mut().find(|members|{
            let a=&ch.batteries[members[0]];
            a.node==b.node && comparable(a,b)
        }) {
            g.push(i);
        } else {
            groups.push(vec![i]);
        }
    }
    if mode<=1 { return groups; }
    let (limit_branch,limit_price)=match mode {
        2 => (0.48,5.0),
        3 => (0.86,8.0),
        4 => (0.34,3.0),
        _ => (0.54,3.5),
    };
    let mut matches=Vec::new();
    for a in 0..groups.len() {
        let ai=groups[a][0];
        let ba=&ch.batteries[ai];
        for b in a+1..groups.len() {
            let bi=groups[b][0];
            let bb=&ch.batteries[bi];
            if !comparable(ba,bb) || ba.node==bb.node {continue;}
            let price_gap=ch.market.day_ahead_prices.iter().step_by(8)
                .map(|p|(p[ba.node]-p[bb.node]).abs()).sum::<f64>()/24.0;
            if price_gap>limit_price {continue;}
            let mut mismatch=0.0;
            if mode>=5 {
                let mut large=0;
                for step in prices {
                    for k in 0..2 {
                        let d=(step[ba.node][k]-step[bb.node][k]).abs();
                        mismatch+=d.min(65.0);
                        large+=usize::from(d>22.0);
                    }
                }
                mismatch/=(prices.len().max(1)*2) as f64;
                if mismatch>7.5 || large>prices.len()/13 {continue;}
            }
            let mut worst=0.0f64;
            let mut l2=0.0;
            let power=ba.power_discharge_mw.min(bb.power_discharge_mw);
            for (row,&limit) in sens.iter().zip(&ch.network.flow_limits) {
                if limit<=1e-6 {continue;}
                let impact=power*(row[ai]-row[bi]).abs()/limit;
                worst=worst.max(impact);
                l2+=impact*impact;
            }
            if worst<=limit_branch {
                matches.push((0.56*worst+0.24*l2.sqrt()+0.20*price_gap/limit_price+0.035*mismatch,a,b));
            }
        }
    }
    matches.sort_unstable_by(|a,b|a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut used=vec![false;groups.len()];
    let cap=if mode==4 {12} else if mode==5 {18} else {usize::MAX};
    let mut joined=0;
    for (_,a,b) in matches {
        if joined>=cap {break;}
        if !used[a] && !used[b] {
            let (lower, upper) = groups.split_at_mut(b);
            lower[a].append(&mut upper[0]);
            used[a]=true;
            used[b]=true;
            joined+=1;
        }
    }
    groups.retain(|g|!g.is_empty());
    debug_assert_eq!(groups.iter().map(Vec::len).sum::<usize>(),n);
    groups
}

impl PilotFleet {
    pub(super) fn new(
        real:&Challenge,sens:&[Vec<f64>],mode:usize,hp:&Hyperparameters,prices:&[Vec<[f64;2]>],
    )->Option<Self> {
        if real.num_batteries!=100 || real.network.num_nodes!=150 || mode==0 { return None; }
        let groups=group_batteries(real,sens,mode,prices);
        if groups.len()>=real.num_batteries { return None; }
        let mut compact=real.clone();
        let mut member=vec![0;real.num_batteries];
        let mut share=vec![0.0;real.num_batteries];
        let mut virtual_groups=Vec::new();
        compact.batteries.clear();
        for (g,indices) in groups.iter().enumerate() {
            let mut asset=real.batteries[indices[0]].clone();
            for &b in &indices[1..] { resize_asset(&mut asset,&real.batteries[b]); }
            if indices.iter().any(|&b|real.batteries[b].node!=asset.node) {
                asset.node=real.network.num_nodes+virtual_groups.len();
                virtual_groups.push(g);
            }
            for &b in indices {
                member[b]=g;
                share[b]=real.batteries[b].capacity_mwh/asset.capacity_mwh;
            }
            compact.batteries.push(asset);
        }
        compact.num_batteries=groups.len();
        // Keep every original PTDF column, topology endpoint, exogenous
        // injection and slack. An extra column is an injection portfolio,
        // expanded proportionally at the existing physical nodes.
        let aliases=virtual_groups.len().max(1);
        compact.network.num_nodes+=aliases;
        compact.network.node_incident_lines.resize_with(compact.network.num_nodes,Vec::new);
        for (l,row) in compact.network.ptdf.iter_mut().enumerate() {
            for &g in &virtual_groups {
                let sum=groups[g].iter().map(|&b|share[b]*real.network.ptdf[l][real.batteries[b].node]).sum();
                row.push(sum);
            }
            if virtual_groups.is_empty() {row.push(0.0);}
        }
        for t in 0..compact.num_steps {
            let p=&real.market.day_ahead_prices[t];
            let to=&mut compact.market.day_ahead_prices[t];
            for &g in &virtual_groups {
                to.push(groups[g].iter().map(|&b|share[b]*p[real.batteries[b].node]).sum());
            }
            if virtual_groups.is_empty(){to.push(0.0);}
            compact.exogenous_injections[t].resize(compact.network.num_nodes,0.0);
        }
        let local_bridges=if hp.step_dual!=0 && virtual_groups.is_empty() {
            compact.network.num_nodes-=1;
            let bridges=local_bridge_batteries(&compact);
            compact.network.num_nodes+=1;
            bridges
        } else {vec![None;compact.network.num_lines]};
        let cache=Mutex::new(ExogenousFlowCache {
            entries:vec![Vec::new();compact.num_steps],
            nominal_reach:OnceLock::new(),
            flow_envelope:OnceLock::new(),
            topology: OnceLock::new(),
            fence_norms:OnceLock::new(),
            lp_basis:Default::default(),
            same_path_basis:Vec::new(),
            pilot_slot:None,
            local_bridges,
        });
        let sens=build_sensitivity(&compact);
        pg_note(5,compact.num_batteries);
        pg_note(8,virtual_groups.len());
        Some(Self{compact,sens,member,groups,share,virtual_groups,cache})
    }

    pub(super) fn cache(&self)->&Mutex<ExogenousFlowCache> { &self.cache }

    pub(super) fn scaling_same_node_dps(&self, dps: &[BatteryDP]) -> Vec<BatteryDP> {
        debug_assert!(!self.has_links());
        self.groups.iter().map(|members| {
            // Members have proportional energy and power and identical node,
            // efficiency and directionally adjusted prices. Bellman total
            // dollars scale by capacity, and the SOC grid scales with MWh.
            let member = members[0];
            let fraction = self.share[member];
            let mut dp = dps[member].clone();
            debug_assert!(dp.levels > 0 && fraction > 0.0);
            dp.soc_lo /= fraction;
            dp.soc_step_inv *= fraction;
            for (index, row) in dp.values.iter_mut().enumerate() {
                for value in row.iter_mut() {
                    *value /= fraction;
                }
                if let Some(shape) = dp.ordered.get_mut(index) {
                    *shape = ordered_actions::shape(row);
                }
            }
            dp
        }).collect()
    }

    pub(super) fn members(&self) -> &[usize] {
        &self.member
    }

    pub(super) fn extend_pair(
        &self,real:&Challenge,prices:&[Vec<[f64;2]>],
    )->Vec<Vec<[f64;2]>> {
        prices.iter().map(|row|{
            let mut out=row.clone();
            for &g in &self.virtual_groups {
                let mut avg=[0.0;2];
                for &b in &self.groups[g] {
                    let v=row[real.batteries[b].node];
                    for k in 0..2 {avg[k]+=self.share[b]*v[k];}
                }
                out.push(avg);
            }
            if self.virtual_groups.is_empty(){out.push([0.0;2]);}
            out
        }).collect()
    }

    pub(super) fn expanding_derate(&self,derate:&[Vec<[f64;2]>])->Vec<Vec<[f64;2]>>{
        if derate.is_empty(){return Vec::new();}
        // MW power is capacity-proportional within every group. Scaling a
        // member's rated MW by the shared derate recovers its MW allocation.
        self.member.iter().map(|&g|derate[g].clone()).collect()
    }

    pub(super) fn expanding_premium(&self,premium:&[Vec<[f64;3]>])->Vec<Vec<[f64;3]>>{
        // A directional $/MWh premium is intensive under proportional MW.
        premium.iter().map(|row|self.member.iter().map(|&g|row[g]).collect()).collect()
    }
}

pub(super) type LineShadow = (usize,bool,f64);
pub(super) type ShadowRound = [Vec<Vec<LineShadow>>; 2];

pub(super) fn shadow_round(n:usize)->ShadowRound {
    std::array::from_fn(|_|vec![Vec::new();n])
}

impl PilotFleet {
    pub(super) fn has_links(&self)->bool { !self.virtual_groups.is_empty() }

    pub(super) fn restore_location(
        &self,
        real:&Challenge,
        sens:&[Vec<f64>],
        premium:&mut [Vec<[f64;3]>],
        shadow:&[ShadowRound;2],
        half:Option<usize>,
        hp:&Hyperparameters,
    ) {
        let n=real.num_batteries;
        let horizon=premium.len();
        let mut adjustment=vec![vec![[0.0;2];n];horizon];
        let w=if hp.pilot_avg_mode!=0 {0.5}else{hp.pilot_damp.clamp(0.0,1.0)};
        for (t,out) in adjustment.iter_mut().enumerate() {
            for path in 0..2 {
                let second=if half.is_none() || half==Some(path) {1}else{0};
                for (stage,weight) in [(0,w*0.5),(second,(1.0-w)*0.5)] {
                    if weight==0.0 {continue;}
                    for &(line,up,mu) in &shadow[stage][path][t] {
                        let mu=mu*(if up {weight}else{-weight})/DELTA_T;
                        for &group in &self.virtual_groups {
                            let common=self.sens[line][group]*mu;
                            for &b in &self.groups[group] {
                                let original=sens[line][b]*mu;
                                out[b][0]+=(-original).max(0.0)-(-common).max(0.0);
                                out[b][1]+=original.max(0.0)-common.max(0.0);
                            }
                        }
                    }
                }
            }
        }
        let radius=hp.pilot_prem_win.max(1);
        for t in 0..horizon {
            let lo=t.saturating_sub(radius);
            let hi=(t+radius+1).min(horizon);
            let scale=1.0/(hi-lo) as f64;
            for &g in &self.virtual_groups {
                for &b in &self.groups[g] {
                    let cap=(0.30*real.market.day_ahead_prices[t][real.batteries[b].node]).clamp(5.0,14.0);
                    let p=&mut premium[t][b];
                    for side in 0..2 {
                        let net=adjustment[lo..hi].iter().map(|x|x[b][side]).sum::<f64>()*scale;
                        p[side+1]=(p[side+1]+net.clamp(-cap,cap)).max(0.0);
                    }
                    p[0]=p[1]-p[2];
                }
            }
        }
    }
}
}

mod fast_lp {
use super::{Challenge, State};

pub(super) struct FlowEnvelope {
    ptdf: f64,
    power: f64,
}

impl FlowEnvelope {
    pub(super) fn new(challenge: &Challenge) -> Option<Self> {
        let mut ptdf = 0.0f64;
        for &value in challenge.network.ptdf.iter().flatten() {
            if !value.is_finite() {
                return None;
            }
            ptdf = ptdf.max(value.abs());
        }
        let power = challenge.batteries.iter().try_fold(0.0f64, |acc, b| {
            let p = b.power_charge_mw.max(b.power_discharge_mw);
            (b.power_charge_mw.is_finite() && b.power_discharge_mw.is_finite()
                && b.power_charge_mw >= 0.0 && b.power_discharge_mw >= 0.0)
                .then_some(acc + p)
        })?;
        (power.is_finite() && ptdf < 1e30 && power < 1e30).then_some(Self { ptdf, power })
    }

    pub(super) fn certify(
        &self, challenge: &Challenge, state: &State, base: &[f64], increment: &[f64],
        original: &[f64], clamped: &[f64], screened: &[bool], projection_error:&[f64],
    ) -> bool {
        let exogenous = state.exogenous_injections.iter().map(|x| x.abs()).sum::<f64>();
        let slack = original.iter().zip(clamped).map(|(&a, &b)| (a - b).abs()).sum::<f64>();
        if !exogenous.is_finite() || !slack.is_finite()
            || clamped.iter().zip(&challenge.batteries).any(|(&x, b)| {
                x < -b.power_charge_mw || x > b.power_discharge_mw
            })
        {
            return false;
        }
        let dimensions = challenge.network.num_nodes + challenge.num_batteries + 8;
        // Both formulas are linear in the same injections.  The factor
        // 128*EPS*n bounds the total first-order rounding of balancing,
        // sensitivity subtraction, each dot product, and the final sum.
        // We use <=1e-6 so the independent nominal row screen's existing
        // 1e-6*(1+envelope) safety pad covers screened lines as well.
        let error = 128.0 * f64::EPSILON * dimensions as f64
            * (1.0 + self.ptdf * (exogenous + self.power + slack))
            + 4.0 * self.ptdf * slack;
        if !error.is_finite() || error > 1e-6 {
            return false;
        }
        challenge.network.flow_limits.iter().zip(base).zip(increment).enumerate()
            .all(|(line, ((&limit, &f0), &df))| {
                limit > 1e-6
                    && (screened.get(line) == Some(&true)
                        || (f0 + df).abs() + error + projection_error.get(line).copied().unwrap_or(0.0) < limit)
            })
    }
}
}

mod row_packets {
//! Evaluate four independent dot products without changing the rounding order
//! inside any one product. A zero-free change list is shared by rows.
use super::dot_seq;

#[inline(always)]
pub(super) fn four(rows: [&[f64]; 4], x: &[f64], nonzero: Option<&[usize]>) -> [f64; 4] {
    let [r0, r1, r2, r3] = rows;
    let mut f = [0.0f64; 4];
    let mut add = |i: usize, a: f64| {
        // All input rows represent the same coordinate vector, and indices
        // in a sparse list come from enumerating that vector in order.
        f[0] += r0[i] * a;
        f[1] += r1[i] * a;
        f[2] += r2[i] * a;
        f[3] += r3[i] * a;
    };
    if let Some(indices) = nonzero {
        for &i in indices {
            add(i, x[i]);
        }
    } else {
        for (i, &a) in x.iter().enumerate() {
            add(i, a);
        }
    }
    f
}

#[inline]
pub(super) fn matrix(mat: &[f64], stride: usize, x: &[f64], output: &mut [f64]) {
    let count = output.len();
    let rows = &mat[..count * stride];
    let mut segments = rows.chunks_exact(4 * stride);
    for (out, block) in output.chunks_exact_mut(4).zip(&mut segments) {
        let (a, rest) = block.split_at(stride);
        let (b, rest) = rest.split_at(stride);
        let (c, d) = rest.split_at(stride);
        out.copy_from_slice(&four([a, b, c, d], x, None));
    }
    let first = count - count % 4;
    for (out, row) in output[first..].iter_mut().zip(segments.remainder().chunks_exact(stride)) {
        *out = dot_seq(row, x);
    }
}

// Removing a product of a finite coefficient and exactly zero keeps the
// same ordered nonzero terms, including when two flips cancel in one device.
#[inline]
pub(super) fn matrix_sparse(
    mat: &[f64], stride: usize, x: &[f64], nonzero: &[usize], output: &mut [f64],
) {
    let count = output.len();
    let rows = &mat[..count * stride];
    let mut segments = rows.chunks_exact(4 * stride);
    for (out, block) in output.chunks_exact_mut(4).zip(&mut segments) {
        let (a, rest) = block.split_at(stride);
        let (b, rest) = rest.split_at(stride);
        let (c, d) = rest.split_at(stride);
        out.copy_from_slice(&four([a, b, c, d], x, Some(nonzero)));
    }
    let first = count - count % 4;
    for (out, row) in output[first..].iter_mut().zip(segments.remainder().chunks_exact(stride)) {
        *out = nonzero.iter().fold(0.0, |acc, &idx| acc + row[idx] * x[idx]);
    }
}
}

mod topology75 {
use tig_challenges::energy_arbitrage::Challenge;

struct Factor {
    order: Vec<usize>,
    diagonal_inverse: Vec<f64>,
    lower: Vec<Vec<(usize, f64)>>,
    nnz: usize,
    norm_l: f64,
    norm_lt: f64,
    norm_d: f64,
    matrix_defect: f64,
}

impl Factor {
    fn from_grid(n: usize, slack: usize, edges: &[(usize, usize)], b: &[f64]) -> Option<Self> {
        let mut a = vec![vec![0.0; n]; n];
        for (&(i, j), &weight) in edges.iter().zip(b) {
            a[i][i] += weight;
            a[j][j] += weight;
            a[i][j] -= weight;
            a[j][i] -= weight;
        }
        let original=a.clone();
        let mut rem = (0..n).filter(|&i| i != slack).collect::<Vec<_>>();
        let mut order = Vec::with_capacity(n-1);
        let mut diagonal_inverse = Vec::with_capacity(n-1);
        let mut lower = Vec::with_capacity(n-1);
        while !rem.is_empty() {
            let select = rem.iter().enumerate().min_by_key(|&(_, &i)| {
                rem.iter().filter(|&&j| j != i && a[i][j] != 0.0).count()
            }).unwrap().0;
            let k = rem.remove(select);
            let diag = a[k][k];
            if !diag.is_finite() || diag <= 1e-12 { return None; }
            let inv = 1.0 / diag;
            let links:Vec<_> = rem.iter().filter_map(|&i| (a[k][i] != 0.0).then_some((i, a[k][i]))).collect();
            for (r, &(i, x)) in links.iter().enumerate() {
                let l = x * inv;
                for &(j, y) in &links[r..] {
                    a[j][i] -= l * y;
                    a[i][j] = a[j][i];
                }
            }
            order.push(k);
            diagonal_inverse.push(inv);
            lower.push(links.into_iter().map(|(i,w)|(i,w*inv)).collect::<Vec<_>>());
        }
        let nnz=lower.iter().map(Vec::len).sum();
        let mut reconstruction=vec![vec![0.0;n];n];
        let mut row_mass=vec![0.0;n];
        let mut row_sum=vec![1.0;n];
        let mut norm_lt=1.0f64;
        let mut norm_d=0.0f64;
        for ((&k,&inv),col) in order.iter().zip(&diagonal_inverse).zip(&lower) {
            let d=1.0/inv;
            norm_d=norm_d.max(d);
            norm_lt=norm_lt.max(1.+col.iter().map(|v|v.1.abs()).sum::<f64>());
            for &(i,a) in col {row_sum[i]+=a.abs();}
            for (i,a) in std::iter::once((k,1.)).chain(col.iter().copied()) {
                for (j,b) in std::iter::once((k,1.)).chain(col.iter().copied()) {
                    if i==slack || j==slack {continue;}
                    let x=d*a*b;
                    reconstruction[i][j]+=x;
                    row_mass[i]+=x.abs();
                }
            }
        }
        let norm_l=row_sum.into_iter().fold(1.0f64,f64::max);
        let gamma=128.0*f64::EPSILON*(n+4) as f64;
        let matrix_defect=(0..n).filter(|&i|i!=slack).map(|i| {
            let err=(0..n).filter(|&j|j!=slack).map(|j|(original[i][j]-reconstruction[i][j]).abs()).sum::<f64>();
            let mass=original[i].iter().map(|x|x.abs()).sum::<f64>();
            err+gamma*(1.0+mass+row_mass[i])
        }).fold(0.0f64,f64::max);
        Some(Self { order, diagonal_inverse, lower, nnz, norm_l, norm_lt, norm_d, matrix_defect })
    }

    fn solve_with_bound(&self,v:&mut [f64],slack:usize,u_l1:f64)->(f64,f64) {
        v[slack]=0.0;
        for (&k,col) in self.order.iter().zip(&self.lower) {
            let x=v[k];
            if x!=0.0 {for &(i,a) in col {v[i]-=a*x;}}
        }
        let z=v.iter().map(|x|x.abs()).fold(0.0f64,f64::max);
        for (&k,&d) in self.order.iter().zip(&self.diagonal_inverse) {v[k]*=d;}
        let w=v.iter().map(|x|x.abs()).fold(0.0f64,f64::max);
        for (&k,col) in self.order.iter().zip(&self.lower).rev() {
            let mut x=v[k];
            for &(i,a) in col {x-=a*v[i];}
            v[k]=x;
        }
        let t=v.iter().map(|x|x.abs()).fold(0.0f64,f64::max);
        // Bounds the local RHS errors of L z = u, D w = z and L^T theta = w.
        // Compose them with the known absolute factor norms to avoid a graph scan.
        let gamma=128.0*f64::EPSILON*(v.len()+4) as f64;
        let forward=gamma*(1.+u_l1+self.norm_l*z);
        let diagonal=gamma*(1.+z);
        let backward=gamma*(1.+w+self.norm_lt*t);
        (t, self.matrix_defect*t+forward+self.norm_l*(diagonal+self.norm_d*backward))
    }


}

pub(crate) struct Book {
    edges: Vec<(usize,usize)>, b: Vec<f64>, source: Vec<usize>, factor: Factor, slack: usize,
    n: usize, degree_factor: f64,
    identity: usize, max_defect: f64, max_row_norm: f64, max_coeff: f64, max_weight: f64,
}

impl Book {
    pub(crate) fn new(ch: &Challenge) -> Option<Self> {
        let grid=&ch.network;
        let n=grid.lines.iter().map(|&(a,b)|a.max(b)).max()?.checked_add(1)?;
        let slack=grid.slack_bus;
        let b=&grid.susceptances;
        if !b.iter().all(|v| v.is_finite() && *v>0.0) || !grid.ptdf.iter().all(|p|p[slack]==0.0) {return None;}
        let edges=&grid.lines;
        if slack>=n || ch.batteries.iter().any(|b|b.node>=n) {return None;}
        let mut degree=vec![0usize;n];
        for &(i,j) in edges {degree[i]+=1; degree[j]+=1;}
        let degree_factor=128.0*f64::EPSILON*(degree.into_iter().max().unwrap_or(0)+4) as f64;
        let source=ch.batteries.iter().map(|x|x.node).collect::<Vec<_>>();
        let mut defect=Vec::with_capacity(edges.len());
        for (l,p) in grid.ptdf.iter().enumerate() {
            let mut div=vec![0.0;n];
            let mut scale=1.+2.0*b[l];
            for (&(i,j),&w) in edges.iter().zip(b) {
                let f=w*(p[i]-p[j]); div[i]+=f; div[j]-=f;
                scale+=2.0*w*(p[i].abs()+p[j].abs());
            }
            let (i,j)=edges[l];div[i]-=b[l];div[j]+=b[l];div[slack]=0.0;
            let row_norm=p[..n].iter().map(|v|v.abs()).sum::<f64>();
            let max_coeff=p[..n].iter().map(|v|v.abs()).fold(0.0,f64::max);
            let defect_bound=div.iter().map(|v|v.abs()).sum::<f64>() + degree_factor*scale;
            defect.push((defect_bound,row_norm,max_coeff));
        }
        let factor=Factor::from_grid(n,slack,edges,b)?;
        let max_defect=defect.iter().map(|x|x.0).fold(0.0,f64::max);
        let max_row_norm=defect.iter().map(|x|x.1).fold(0.0,f64::max);
        let max_coeff=defect.iter().map(|x|x.2).fold(0.0,f64::max);
        let max_weight=b.iter().copied().fold(0.0,f64::max);
        let identity=grid.ptdf.as_ptr() as usize;
        Some(Self {edges:edges.clone(),b:b.clone(),source,factor,slack,n,degree_factor,
                   identity,max_defect,max_row_norm,max_coeff,max_weight})
    }

    pub(crate) fn matches(&self,ch:&Challenge)->bool {
        self.identity==(ch.network.ptdf.as_ptr() as usize)
            && ch.batteries.len()==self.source.len()
            && ch.batteries.iter().zip(&self.source).all(|(b,&node)|b.node==node)
    }
    pub(crate) fn fill_actions(&self, action:&[f64], u:&mut Vec<f64>) {
        u.resize(self.n,0.0);u.fill(0.0);
        for (&i,&a) in self.source.iter().zip(action) {u[i]+=a;}
        u[self.slack]=0.0;
    }
    pub(crate) fn solve_angles(&self,u:&mut [f64],rhs_l1:f64)->f64 {
        let (scale,res)=self.factor.solve_with_bound(u,self.slack,rhs_l1);
        let dot=128.0*f64::EPSILON*(self.source.len()+4) as f64;
        scale*self.max_defect+self.max_row_norm*res+dot*(1.+rhs_l1*(self.max_coeff+self.max_row_norm))
            +self.degree_factor*2.0*scale*self.max_weight
    }
    pub(crate) fn line_from_angles(&self,l:usize,u:&[f64])->f64 {
        let (i,j)=self.edges[l];self.b[l]*(u[i]-u[j])
    }
}

thread_local!{
    static ANGLES:std::cell::RefCell<Vec<f64>> = const {std::cell::RefCell::new(Vec::new())};
}

pub(super) struct Projection<'a> {
    model: &'a Book,
    angles: Option<Vec<f64>>,
    error: f64,
}

impl<'a> Projection<'a> {
    pub(super) fn new(model: &'a Book, ch:&Challenge, action:&[f64], rows:usize)->Option<Self> {
        let min_rows=(2*model.factor.nnz+2*model.edges.len())/action.len().max(1)+4;
        if rows<min_rows || !model.matches(ch) || !action.iter().all(|u|u.is_finite()) {return None;}
        let mut angles = ANGLES.with(|cache| cache.take());
        model.fill_actions(action,&mut angles);
        let action_l1=action.iter().map(|u|u.abs()).sum();
        let error=model.solve_angles(&mut angles,action_l1);
        Some(Self { model, angles: Some(angles), error })
    }

    pub(super) fn certified(&self,line:usize,lo:f64,hi:f64)->Option<(f64,f64)> {
        let increment=self.model.line_from_angles(line, self.angles.as_deref()?);
        let error=self.error+128.0*f64::EPSILON*(1.0+lo.abs()+hi.abs());
        (increment-error>=lo && increment+error<=hi).then_some((increment,error))
    }
}

impl Drop for Projection<'_> {
    fn drop(&mut self) {
        if let Some(angles) = self.angles.take() {
            ANGLES.with(|cache| cache.replace(angles));
        }
    }
}
}


#[inline(always)]
fn c75_note(_:usize,_:usize) {}
mod ordered_actions {
pub(super) type Shape = [f64; 2];

// [maximum absolute level value, upper bound on positive slope drift per
// SOC grid cell]. A weakly convex numerical defect is allowed.
pub(super) fn shape(row: &[f64]) -> Shape {
    let size = row.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if !size.is_finite() || row.iter().any(|v| !v.is_finite()) {
        return [f64::INFINITY; 2];
    }
    let rounding = 16.0*f64::EPSILON*size;
    let drift = row.windows(3).map(|v| ((v[2]-v[1])-(v[1]-v[0])).max(0.0) + rounding).sum();
    [size, drift]
}

pub(super) fn slope_bounds(
    row: &[f64], defect: f64, step_inv: f64, lo: f64, hi: f64,
) -> [f64; 2] {
    let left = ((lo as usize).saturating_sub(1)).min(row.len()-2);
    let right = (hi.ceil() as usize).min(row.len()-2);
    let max_slope = (row[left+1] - row[left] + defect) * step_inv;
    let min_slope = (row[right+1] - row[right] - defect) * step_inv;
    [min_slope, max_slope]
}

// If the average slope of a chord exceeds the maximum upward change of
// slope, points left of the chord can't beat its right endpoint. An
// analogous negative chord excludes the right. Ambiguous locations keep
// the original evaluation and its earliest-point tie break.
pub(super) fn scan(
    mut xs: &[f64],
    value: &impl Fn(f64) -> f64,
    evaluate: &mut impl FnMut(f64),
    roundoff: f64,
    drift: f64,
    monotone: [f64; 2],
) {
    if xs.len() >= 2 {
        if monotone[0] > 0.0 {
            let limit = xs[xs.len()-1] - roundoff/monotone[0];
            xs = &xs[xs.partition_point(|x| *x < limit)..];
        } else if monotone[1] < 0.0 {
            let limit = xs[0] - roundoff/monotone[1];
            xs = &xs[..xs.partition_point(|x| *x <= limit)];
        }
    }
    while xs.len() >= 9 {
        let left = xs.len() / 3;
        let right = xs.len()-1-left;
        let margin = roundoff + drift*(xs[right]-xs[left]);
        let gain = value(xs[right])-value(xs[left]);
        if gain > margin {
            xs = &xs[left+1..];
        } else if gain < -margin {
            xs = &xs[..right];
        } else {
            break;
        }
    }
    for &x in xs { evaluate(x); }
}
}

mod flow_fence {
// A line can reuse its last certified headroom while the total dispatch
// movement remains inside either the L2 or the infinity-norm ball.
pub(super) fn line_norms(sens: &[Vec<f64>]) -> Vec<[f64; 2]> {
    sens.iter().map(|row| {
        let one = row.iter().map(|x|x.abs()).sum::<f64>();
        let two = row.iter().map(|x|x*x).sum::<f64>().sqrt();
        [one, two]
    }).collect()
}

#[derive(Clone, Copy)]
struct Anchor {
    flow: f64,
    max_action: f64,
    travel: [f64; 2],
}

pub(super) struct FlowFence<'a> {
    norms: &'a [[f64; 2]],
    anchors: Vec<Option<Anchor>>,
    prior: Vec<f64>,
    max_action: f64,
    travel: [f64; 2],
}

impl<'a> FlowFence<'a> {
    pub(super) fn new(norms: &'a [[f64;2]], n: usize) -> Self {
        Self { norms, anchors:vec![None; norms.len()], prior:vec![0.0;n], max_action:0.0, travel:[0.0;2] }
    }

    pub(super) fn advance(&mut self, action: &[f64]) {
        let mut square = 0.0;
        let mut largest: f64 = 0.0;
        self.max_action = 0.0;
        for (old, &new) in self.prior.iter_mut().zip(action) {
            let d = new - *old;
            if !d.is_finite() {
                self.travel = [f64::INFINITY; 2];
            }
            largest = largest.max(d.abs());
            square += d*d;
            self.max_action = self.max_action.max(new.abs());
            *old = new;
        }
        self.travel[0] += largest;
        self.travel[1] += square.sqrt();
    }

    pub(super) fn permits_skip(&self, l: usize, upper: f64, lower: f64) -> bool {
        let Some(a) = self.anchors[l] else { return false; };
        let [one,two] = self.norms[l];
        let inflate = 128.0 * f64::EPSILON;
        let l_inf = (self.travel[0]-a.travel[0]) + inflate*(1.0 + self.travel[0]);
        let l_two = (self.travel[1]-a.travel[1]) + inflate*(1.0 + self.travel[1]);
        let variation = (one*l_inf).min(two*l_two);
        let rounding = 1e-10 * (1.0 + one * self.max_action.max(a.max_action)
            + a.flow.abs() + upper.abs() + lower.abs() + variation);
        let bound = variation + rounding;
        bound.is_finite() && a.flow + bound < upper && -a.flow + bound < lower
    }

    pub(super) fn observe(&mut self, line: usize, flow: f64) {
        self.anchors[line] = Some(Anchor { flow, max_action:self.max_action, travel:self.travel });
    }
}
}


#[derive(Serialize, Deserialize, Clone, Copy)]
#[serde(default)]
pub struct Hyperparameters {
    pub dp_soc_levels: usize,
    pub dp_action_levels: usize,
    pub policy_action_levels: usize,
    pub proj_max_iters: usize,
    pub grad_outer_iters: usize,
    pub grad_ls_iters: usize,
    pub bisect_iters: usize,
    pub coord_polish_passes: usize,
    pub lookahead_horizon: usize,
    pub fuel_budget: u64,
    pub num_seeds: usize,
    pub seed_order_mode: usize,
    pub extra_seed_mode: usize,
    pub rollout_window: usize,
    pub pga_pool_claim_pct: usize,
    pub extra_seed_iters_pct: usize,
    pub pga_dom_prune_pct: usize,
    pub use_momentum: bool,

    #[serde(default)]
    pub use_cosine_beta: bool,

    pub use_pair_polish: bool,
    #[serde(default)]
    pub anticipate_lmp: bool,
    #[serde(default)]
    pub use_joint_pair_polish: bool,
    #[serde(default = "default_joint_pair_budget")]
    pub joint_pair_budget: usize,
    #[serde(default)]
    pub joint_pair_early_exit_k: usize,

    #[serde(default)]
    pub use_joint_triplet_polish: bool,
    #[serde(default = "default_joint_triplet_top_k")]
    pub joint_triplet_top_k: usize,
    #[serde(default = "default_joint_triplet_budget")]
    pub joint_triplet_budget: usize,

    #[serde(default)]
    pub use_pga_precond: bool,
    #[serde(default = "default_pga_precond_clamp")]
    pub pga_precond_clamp: f64,

    #[serde(default)]
    pub pga_nm_memory: usize,

    #[serde(default)]
    pub pair_alpha_interval: bool,

    #[serde(default = "default_pair_alpha_max_passes")]
    pub pair_alpha_max_passes: usize,

    #[serde(default = "default_pair_alpha_n_samp")]
    pub pair_alpha_n_samp: usize,
    #[serde(default)]
    pub pair_price_sorted: bool,
    #[serde(default)]
    pub use_lp_dispatch: bool,
    #[serde(default)]
    pub lp_max_lines: usize,
    #[serde(default)]
    pub lp_pivot_budget: usize,

    #[serde(default)]
    pub use_dual_dispatch: bool,
    #[serde(default = "default_admm_iters")]
    pub max_admm_iters: usize,
    #[serde(default = "default_admm_rho")]
    pub admm_rho: f64,

    #[serde(default)]
    pub use_mpc_lookahead: bool,
    #[serde(default = "default_mpc_horizon")]
    pub mpc_horizon: usize,
    #[serde(default = "default_mpc_n_cand")]
    pub mpc_n_cand: usize,
    #[serde(default)]
    pub mpc_pivot_threshold: f64,
    #[serde(default)]
    pub mpc_use_rt_gate: bool,

    #[serde(default)]
    pub use_sqdp: bool,

    #[serde(default)]
    pub use_coupling_cut: bool,

    #[serde(default)]
    pub use_aggregate_reg: bool,
    #[serde(default)]
    pub agg_reg_lambda: f64,
    #[serde(default)]
    pub use_ptdf_ct: bool,
    #[serde(default = "default_ct_step_eta")]
    pub ct_step_eta: f64,
    #[serde(default)]
    pub ct_ref_kappa: f64,
    #[serde(default)]
    pub ct_gdd_alpha: f64,
    #[serde(default)]
    pub ct_vq_v: f64,

    #[serde(default)]
    pub use_dp_value_shift: bool,

    #[serde(default = "default_dp_value_curv_coef")]
    pub dp_value_curv_coef: f64,

    #[serde(default)]
    pub use_composite_wv: bool,
    #[serde(default = "default_cwv_lambda")]
    pub cwv_lambda: f64,
    #[serde(default = "default_cwv_agg_levels")]
    pub cwv_agg_levels: usize,
    #[serde(default = "default_cwv_clusters")]
    pub cwv_clusters: usize,
    #[serde(default = "default_premium_shape_gamma")]
    pub premium_shape_gamma: f64,
    #[serde(default)]
    pub use_ratio_avg_premium: bool,
    #[serde(default = "default_proj_relax")]
    pub proj_relax: f64,
    #[serde(default)]
    pub use_gram_incremental_proj: bool,

    #[serde(default)]
    pub use_basin_hop: bool,
    #[serde(default = "default_basin_hop_scale")]
    pub basin_hop_scale: f64,
    #[serde(default = "default_basin_hop_k")]
    pub basin_hop_k: usize,
    #[serde(default)]
    pub oco_full_rebuild: bool,
    #[serde(default)]
    pub ct_round2_eta_frac: f64,
    #[serde(default)]
    pub use_fallback_project: bool,
    #[serde(default = "default_use_price_table")]
    pub use_price_table: bool,
    #[serde(default = "default_pt_sigma_scale")]
    pub pt_sigma_scale: f64,
    #[serde(default)]
    pub pt_window_only: bool,
    #[serde(default = "default_pt_clip_pct")]
    pub pt_clip_pct: usize,
    #[serde(default = "default_pt_blend")]
    pub pt_blend: f64,
    #[serde(default = "default_use_block_lp")]
    pub use_block_lp: bool,
    #[serde(default = "default_blk_w")]
    pub blk_w: usize,
    #[serde(default = "default_blk_pivot_budget")]
    pub blk_pivot_budget: usize,
    #[serde(default = "default_blk_flow_margin")]
    pub blk_flow_margin: f64,
    #[serde(default = "default_blk_term_k")]
    pub blk_term_k: usize,
    #[serde(default = "default_blk_lazy_rounds")]
    pub blk_lazy_rounds: usize,
    #[serde(default = "default_blk_row_cap")]
    pub blk_row_cap: usize,
    #[serde(default = "default_blk_add_cap")]
    pub blk_add_cap: usize,
    #[serde(default = "default_blk_drop_tol")]
    pub blk_drop_tol: f64,
    #[serde(default = "default_blk_trust")]
    pub blk_trust: f64,
    #[serde(default)]
    pub blk_prem: f64,
    #[serde(default = "default_blk_px_mode")]
    pub blk_px_mode: usize,
    #[serde(default = "default_blk_duty")]
    pub blk_duty: usize,
    #[serde(default = "default_blk_curv_tol")]
    pub blk_curv_tol: f64,
    #[serde(default = "default_pre_dp_cheap")]
    pub pre_dp_cheap: bool,
    #[serde(default = "default_blk_hot_mem")]
    pub blk_hot_mem: usize,
    #[serde(default = "default_ct_premium")]
    pub ct_premium: usize,
    #[serde(default = "default_blk_soc_lazy")]
    pub blk_soc_lazy: usize,
    #[serde(default = "default_blk_w_tail")]
    pub blk_w_tail: usize,
    #[serde(default = "default_blk_head_pct")]
    pub blk_head_pct: usize,
    #[serde(default)]
    pub rt_prem_scale: f64,
    #[serde(default)]
    pub blk_polish: usize,
    #[serde(default = "default_dp_gh_points")]
    pub dp_gh_points: usize,
    #[serde(default)]
    pub dp_jump_bins: usize,
    #[serde(default = "default_dp_power_scale")]
    pub dp_power_scale: f64,
    #[serde(default)]
    pub dp_power_scale_dis: f64,
    #[serde(default)]
    pub dp_derate_mode: usize,
    #[serde(default)]
    pub dp_derate_scale: f64,
    #[serde(default)]
    pub dp_derate_floor: f64,
    #[serde(default = "default_step_seg_k")]
    pub step_seg_k: usize,
    #[serde(default = "default_step_dual")]
    pub step_dual: usize,
    #[serde(default = "default_pilot_paths")]
    pub pilot_paths: usize,
    #[serde(default = "default_pilot_gamma")]
    pub pilot_gamma: f64,
    #[serde(default = "default_pilot_soc_levels")]
    pub pilot_soc_levels: usize,
    #[serde(default = "default_pilot_gh")]
    pub pilot_gh: usize,
    #[serde(default = "default_pilot_prem_mode")]
    pub pilot_prem_mode: usize,
    #[serde(default = "default_pilot_prem_scale")]
    pub pilot_prem_scale: f64,
    #[serde(default = "default_pilot_prem_win")]
    pub pilot_prem_win: usize,
    #[serde(default)]
    pub pilot_no_derate: usize,
    #[serde(default)]
    pub pilot_iters: usize,
    #[serde(default)]
    pub pilot_damp: f64,
    #[serde(default)]
    pub pilot_cheap_mid: usize,
    #[serde(default)]
    pub pilot_mean_path: usize,
    pub search_dispatch_segments: Option<usize>,
    pub search_pilot_rounds: Option<usize>,
    pub search_pilot_fold: Option<bool>,
    #[serde(default)]
    pub search_fold_premium_pass: bool,
    pub search_pilot_stride: usize,
    pub search_pilot_table: bool,
    // Bit 0 enables the pilot table, bit 1 enables the live continuation table.
    pub search_water_dp: usize,
    pub search_spread_model: usize,
    pub search_stop_segments: f64,
    #[serde(default)]
    pub search_sale_option: usize,
    #[serde(default)]
    pub search_sale_spread: usize,
    #[serde(default)]
    pub search_late_relief: f64,
    #[serde(default)]
    pub search_cache_dp_transitions: bool,
    #[serde(default)]
    pub search_premium_edges: f64,
    #[serde(default)]
    pub search_derate_block: usize,
    pub search_term_stack: bool,
    pub search_screen_lines: bool,
    pub search_basis_reuse: usize,
    pub search_lp_frontier: bool,
    pub search_pilot_blocks: usize,
    pub search_pilot_fleet: usize,
    pub search_pilot_polish: usize,
    pub search_pilot_fleet_batch: usize,
    pub search_lp_batch: usize,
    pub search_lp_certify: bool,
    pub search_lp_topology: bool,
    pub search_lp_pivots: usize,
    pub search_lp_row_packets: usize,
    pub search_ordered_dp: bool,
    pub search_flow_fence: bool,
    pub search_lp_subscan: usize,
    pub search_reuse_pilot: bool,
    pub search_pilot_knots: usize,
    pub search_pilot_derate_refresh: f64,
    pub search_pilot_distill: f64,
    pub search_pilot_hybrid: usize,
    pub search_tail_quantile: f64,
    pub search_terminal_region: usize,
    pub search_terminal_region_start: usize,
    pub search_terminal_region_strength: f64,
    pub search_direct_live_lp: bool,
    pub search_independent_pilot: bool,
    pub search_lead_start: usize,
    pub search_lead_stride: usize,
    pub search_lead_strength: f64,
    pub search_joint_start: usize,
    pub search_joint_stride: usize,
    pub search_joint_strength: f64,
    pub search_joint_center: bool,
    pub search_joint_risk: f64,
    pub search_expert_weight: f64,
    pub search_expert_cap: f64,
    pub search_expert_gate: usize,
    pub search_expert_gate_width: f64,
    pub search_expert_start: usize,
    pub search_expert_end: usize,
    pub search_expert_fade: usize,
    pub search_teach66: usize,
    pub inventory_value83: [f64;18],
    pub rolling_cap: usize,
    pub observed_window: usize,
    pub cash_policy5: usize,
    pub reservation_curve87:[f64;8],
    pub search_queue_mode: usize,
    pub search_queue_strength: f64,
    pub search_queue_start: usize,
    pub search_queue_groups: usize,
    #[serde(default = "default_pilot_seg_k")]
    pub pilot_seg_k: usize,
    #[serde(default = "default_pilot_der_win")]
    pub pilot_der_win: usize,
    #[serde(default = "default_pilot_der_shrink")]
    pub pilot_der_shrink: f64,
    #[serde(default)]
    pub pilot_avg_mode: usize,
    #[serde(default = "default_prem_split")]
    pub prem_split: f64,
}

fn default_blk_soc_lazy() -> usize {
    1
}

fn default_blk_w_tail() -> usize {
    3
}

fn default_blk_head_pct() -> usize {
    100
}

fn default_ct_premium() -> usize {
    1
}

fn default_blk_hot_mem() -> usize {
    2
}

fn default_pre_dp_cheap() -> bool {
    true
}

fn default_blk_term_k() -> usize {
    4
}

fn default_blk_lazy_rounds() -> usize {
    12
}

fn default_blk_row_cap() -> usize {
    900
}

fn default_blk_add_cap() -> usize {
    600
}

fn default_blk_drop_tol() -> f64 {
    1e-3
}

fn default_blk_trust() -> f64 {
    1.0
}

fn default_blk_px_mode() -> usize {
    2
}

fn default_blk_duty() -> usize {
    1
}

fn default_blk_curv_tol() -> f64 {
    20.0
}

fn default_dp_gh_points() -> usize {
    7
}
fn default_dp_power_scale() -> f64 {
    0.45
}
fn default_step_seg_k() -> usize {
    4
}
fn default_step_dual() -> usize {
    1
}
fn default_pilot_paths() -> usize {
    2
}
fn default_pilot_gamma() -> f64 {
    0.5
}
fn default_pilot_soc_levels() -> usize {
    33
}
fn default_pilot_gh() -> usize {
    5
}
fn default_pilot_prem_mode() -> usize {
    2
}
fn default_pilot_prem_scale() -> f64 {
    0.7
}
fn default_pilot_prem_win() -> usize {
    2
}
fn default_prem_split() -> f64 {
    0.0
}

fn default_pilot_der_win() -> usize {
    0
}

fn default_pilot_der_shrink() -> f64 {
    0.0
}

fn default_pilot_seg_k() -> usize {
    1
}
fn default_use_block_lp() -> bool {
    true
}

fn default_blk_w() -> usize {
    1
}

fn default_blk_pivot_budget() -> usize {
    20000
}

fn default_blk_flow_margin() -> f64 {
    1e-4
}

fn default_pt_blend() -> f64 {
    1.0
}

fn default_pt_sigma_scale() -> f64 {
    1.0
}

fn default_pt_clip_pct() -> usize {
    75
}

fn default_use_price_table() -> bool {
    true
}

const MOMENTUM_BETA: f64 = 0.999;
const BETA_END: f64 = 0.7;
const PAIR_POLISH_ALPHA: f64 = 0.125;
const PAIR_POLISH_BUDGET: usize = 64;
const LMP_THRESHOLD: f64 = 0.5;
const LMP_PREMIUM_SCALE: f64 = 2.0;

fn default_joint_pair_budget() -> usize {
    64
}

fn default_joint_triplet_top_k() -> usize {
    15
}

fn default_joint_triplet_budget() -> usize {
    300
}

fn default_pga_precond_clamp() -> f64 {
    8.0
}

fn default_pair_alpha_max_passes() -> usize {
    20
}

fn default_pair_alpha_n_samp() -> usize {
    8
}

fn default_admm_iters() -> usize {
    6
}

fn default_admm_rho() -> f64 {
    0.2
}

fn default_mpc_horizon() -> usize {
    12
}

fn default_mpc_n_cand() -> usize {
    5
}

fn default_ct_step_eta() -> f64 {
    0.25
}

fn default_cwv_lambda() -> f64 {
    0.25
}

fn default_basin_hop_scale() -> f64 {
    0.05
}

fn default_basin_hop_k() -> usize {
    4
}

fn default_cwv_agg_levels() -> usize {
    65
}

fn default_cwv_clusters() -> usize {
    1
}

fn default_dp_value_curv_coef() -> f64 {
    0.5
}

fn default_premium_shape_gamma() -> f64 {
    1.0
}

fn default_proj_relax() -> f64 {
    1.0
}

#[inline(always)]
fn shape_proba(proba: f64, gamma: f64) -> f64 {
    if gamma == 1.0 {
        proba
    } else {
        proba.powf(gamma)
    }
}

impl Default for Hyperparameters {
    fn default() -> Self {
        Self {
            dp_soc_levels: 33,
            dp_action_levels: 17,
            policy_action_levels: 65,
            proj_max_iters: 80,
            grad_outer_iters: 25,
            grad_ls_iters: 6,
            bisect_iters: 30,
            coord_polish_passes: 1,
            lookahead_horizon: 24,
            fuel_budget: 0,
            num_seeds: 3,
            seed_order_mode: 0,
            extra_seed_mode: 0,
            rollout_window: 12,
            pga_pool_claim_pct: 100,
            extra_seed_iters_pct: 100,
            pga_dom_prune_pct: 0,
            use_momentum: false,
            use_cosine_beta: false,
            use_pair_polish: false,
            anticipate_lmp: false,
            use_joint_pair_polish: false,
            joint_pair_budget: 64,
            joint_pair_early_exit_k: 0,
            use_joint_triplet_polish: false,
            joint_triplet_top_k: 15,
            joint_triplet_budget: 300,
            use_pga_precond: false,
            pga_precond_clamp: 8.0,
            pga_nm_memory: 0,
            pair_alpha_interval: false,
            pair_alpha_max_passes: 20,
            pair_alpha_n_samp: 8,
            pair_price_sorted: false,
            use_lp_dispatch: false,
            lp_max_lines: 0,
            lp_pivot_budget: 0,
            use_dual_dispatch: false,
            max_admm_iters: 6,
            admm_rho: 0.2,
            use_mpc_lookahead: false,
            mpc_horizon: 12,
            mpc_n_cand: 5,
            mpc_pivot_threshold: 0.0,
            mpc_use_rt_gate: false,
            use_sqdp: false,
            use_coupling_cut: false,
            use_aggregate_reg: false,
            agg_reg_lambda: 0.0,
            use_ptdf_ct: false,
            ct_step_eta: 0.25,
            ct_ref_kappa: 0.0,
            ct_gdd_alpha: 0.0,
            ct_vq_v: 0.0,
            use_dp_value_shift: false,
            dp_value_curv_coef: 0.5,
            use_composite_wv: false,
            cwv_lambda: 0.25,
            cwv_agg_levels: 65,
            cwv_clusters: 1,
            premium_shape_gamma: 1.0,
            use_ratio_avg_premium: false,
            proj_relax: 1.0,
            use_gram_incremental_proj: false,
            use_basin_hop: false,
            basin_hop_scale: 0.05,
            basin_hop_k: 4,
            oco_full_rebuild: false,
            ct_round2_eta_frac: 0.0,
            use_fallback_project: false,
            use_price_table: true,
            pt_sigma_scale: 1.0,
            pt_window_only: false,
            pt_clip_pct: 75,
            pt_blend: 1.0,
            use_block_lp: true,
            blk_w: 1,
            blk_pivot_budget: 20000,
            blk_flow_margin: 1e-4,
            blk_term_k: 4,
            blk_lazy_rounds: 12,
            blk_row_cap: 900,
            blk_add_cap: 600,
            blk_drop_tol: 1e-3,
            blk_trust: 1.0,
            blk_prem: 0.0,
            blk_px_mode: 2,
            blk_duty: 1,
            blk_curv_tol: 20.0,
            pre_dp_cheap: true,
            blk_hot_mem: 2,
            ct_premium: 1,
            blk_soc_lazy: 1,
            blk_w_tail: 3,
            blk_head_pct: 100,
            rt_prem_scale: 0.0,
            blk_polish: 0,
            dp_gh_points: 7,
            dp_jump_bins: 0,
            dp_power_scale: 0.45,
            dp_power_scale_dis: 0.0,
            dp_derate_mode: 0,
            dp_derate_scale: 0.0,
            dp_derate_floor: 0.0,
            step_seg_k: 4,
            step_dual: 1,
            pilot_paths: 2,
            pilot_gamma: 0.5,
            pilot_soc_levels: 33,
            pilot_gh: 5,
            pilot_prem_mode: 2,
            pilot_prem_scale: 0.7,
            pilot_prem_win: 2,
            pilot_no_derate: 0,
            pilot_iters: 1,
            pilot_damp: 0.0,
            pilot_cheap_mid: 0,
            pilot_mean_path: 0,
            search_dispatch_segments: None,
            search_pilot_rounds: None,
            search_pilot_fold: None,
            search_fold_premium_pass: false,
            search_pilot_stride: 1,
            search_pilot_table: false,
            search_water_dp: 0,
            search_spread_model: 0,
            search_stop_segments: 0.0,
            search_sale_option: 0,
            search_sale_spread: 0,
            search_late_relief: 0.0,
            search_cache_dp_transitions: false,
            search_premium_edges: 0.0,
            search_derate_block: 0,
            search_term_stack: false,
            search_screen_lines: false,
            search_basis_reuse: 0,
            search_lp_frontier: false,
            search_pilot_blocks: 0,
            search_pilot_fleet: 0,
            search_pilot_polish: 0,
            search_pilot_fleet_batch: 0,
            search_lp_batch: 0,
            search_lp_certify: false,
            search_lp_topology: false,
            search_lp_pivots: 0,
            search_lp_row_packets: 0,
            search_ordered_dp: false,
            search_flow_fence: false,
            search_lp_subscan: 0,
            search_reuse_pilot: false,
            search_pilot_knots: 0,
            search_pilot_derate_refresh: 0.0,
            search_pilot_distill: 0.0,
            search_pilot_hybrid: 0,
            search_tail_quantile: 0.0,
            search_terminal_region: 0,
            search_terminal_region_start: 120,
            search_terminal_region_strength: 1.0,
            search_direct_live_lp: false,
            search_independent_pilot: false,
            search_lead_start: 128,
            search_lead_stride: 2,
            search_lead_strength: 0.0,
            search_joint_start: 120,
            search_joint_stride: 4,
            search_joint_strength: 0.0,
            search_joint_center: false,
            search_joint_risk: 0.0,
            search_expert_weight: 0.0,
            search_expert_cap: 0.5,
            search_expert_gate: 0,
            search_expert_gate_width: 0.25,
            search_expert_start: 0,
            search_expert_end: 0,
            search_expert_fade: 8,
            search_teach66: 0,
            inventory_value83: [0.;18],
            rolling_cap: 0,
            observed_window: 0,
            cash_policy5: 0,
            reservation_curve87:[0.;8],
            search_queue_mode: 0,
            search_queue_strength: 0.0,
            search_queue_start: 0,
            search_queue_groups: 8,
            pilot_seg_k: 1,
            pilot_der_win: 0,
            pilot_der_shrink: 0.0,
            pilot_avg_mode: 0,
            prem_split: 0.0,
        }
    }
}

impl Hyperparameters {
    fn parse(raw: &Option<Map<String, Value>>) -> Result<Self> {
        let mut hp: Self = match raw {
            Some(map) => serde_json::from_value(Value::Object(map.clone()))
                .map_err(|e| anyhow!("invalid hyperparameters: {}", e))?,
            None => Self::default(),
        };
        hp.dp_soc_levels = hp.dp_soc_levels.max(2);
        hp.dp_action_levels = hp.dp_action_levels.max(3);
        hp.policy_action_levels = hp.policy_action_levels.max(3);
        hp.proj_max_iters = hp.proj_max_iters.max(1);
        hp.grad_ls_iters = hp.grad_ls_iters.max(1);
        hp.bisect_iters = hp.bisect_iters.max(1);
        hp.lookahead_horizon = hp.lookahead_horizon.max(1);
        hp.num_seeds = hp.num_seeds.max(1);
        hp.max_admm_iters = hp.max_admm_iters.max(1);
        hp.admm_rho = hp.admm_rho.max(1e-6);
        hp.mpc_n_cand = hp.mpc_n_cand.max(2);
        hp.mpc_horizon = hp.mpc_horizon.max(1);
        hp.cwv_agg_levels = hp.cwv_agg_levels.max(2);
        hp.cwv_clusters = hp.cwv_clusters.max(1);
        hp.premium_shape_gamma = hp.premium_shape_gamma.max(0.1);
        hp.proj_relax = hp.proj_relax.clamp(1.0, 1.99);
        hp.ct_round2_eta_frac = hp.ct_round2_eta_frac.clamp(0.0, 1.0);
        hp.blk_w = hp.blk_w.clamp(1, 24);
        hp.blk_pivot_budget = hp.blk_pivot_budget.max(200);
        hp.blk_flow_margin = hp.blk_flow_margin.max(0.0);
        hp.blk_term_k = hp.blk_term_k.min(64);
        hp.blk_lazy_rounds = hp.blk_lazy_rounds.clamp(1, 32);
        hp.blk_row_cap = hp.blk_row_cap.clamp(0, 20000);
        hp.blk_add_cap = hp.blk_add_cap.clamp(1, 20000);
        hp.blk_drop_tol = hp.blk_drop_tol.max(0.0);
        hp.blk_trust = hp.blk_trust.clamp(0.0, 1.0);
        hp.blk_duty = hp.blk_duty.clamp(1, 64);
        hp.blk_curv_tol = hp.blk_curv_tol.max(0.0);
        hp.blk_soc_lazy = hp.blk_soc_lazy.min(1);
        hp.blk_w_tail = hp.blk_w_tail.min(24);
        hp.blk_head_pct = hp.blk_head_pct.min(100);
        hp.search_pilot_knots = hp.search_pilot_knots.min(2);
        hp.search_pilot_derate_refresh = hp.search_pilot_derate_refresh.clamp(0.0, 1.0);
        hp.search_tail_quantile = hp.search_tail_quantile.clamp(0.0, 0.98);
        hp.search_terminal_region = hp.search_terminal_region.min(2);
        hp.search_terminal_region_strength = hp.search_terminal_region_strength.clamp(0.0, 2.0);
        hp.search_lead_stride = hp.search_lead_stride.clamp(1, 8);
        hp.search_lead_strength = hp.search_lead_strength.clamp(0.0, 2.0);
        hp.search_joint_stride = hp.search_joint_stride.clamp(3, 16);
        hp.search_joint_strength = hp.search_joint_strength.clamp(0.0, 2.0);
        hp.search_joint_risk = hp.search_joint_risk.clamp(0.0, 1.0);
        hp.search_expert_weight = hp.search_expert_weight.clamp(0.0, 1.0);
        hp.search_expert_cap = hp.search_expert_cap.clamp(0.0, 2.0);
        hp.search_expert_gate = hp.search_expert_gate.min(3);
        hp.search_expert_gate_width = hp.search_expert_gate_width.clamp(0.0, 2.0);
        hp.search_queue_mode = hp.search_queue_mode.min(2);
        hp.search_queue_strength = hp.search_queue_strength.clamp(0.0, 2.0);
        hp.search_queue_groups = hp.search_queue_groups.clamp(1, 12);
        Ok(hp)
    }
}

struct ExogenousFlowCache {
    entries: Vec<Vec<(Vec<f64>, Vec<f64>)>>,
    local_bridges: Vec<Option<usize>>,
    nominal_reach: OnceLock<Vec<f64>>,
    flow_envelope: OnceLock<Option<std::sync::Arc<fast_lp::FlowEnvelope>>>,
    topology: OnceLock<Option<std::sync::Arc<topology75::Book>>>,
    fence_norms: OnceLock<std::sync::Arc<Vec<[f64;2]>>>,
    lp_basis: [dual_simplex::BasisSeed; 2],
    same_path_basis: Vec<dual_simplex::BasisSeed>,
    pilot_slot: Option<usize>,
}

struct LocalBoundPresolve {
    bounds: Vec<(f64, f64)>,
    certified: Vec<bool>,
    sources: Vec<[Option<(usize, bool)>; 2]>,
}

fn local_bridge_batteries(challenge: &Challenge) -> Vec<Option<usize>> {
    let net = &challenge.network;
    let mut owners = vec![None; net.num_lines];
    if net.slack_bus >= net.num_nodes || net.lines.len() != net.num_lines {
        return owners;
    }
    let mut adjacency = vec![Vec::<(usize, usize)>::new(); net.num_nodes];
    for (l, &(a, b)) in net.lines.iter().enumerate() {
        if a >= net.num_nodes || b >= net.num_nodes {
            return owners;
        }
        adjacency[a].push((b, l));
        adjacency[b].push((a, l));
    }
    let mut counts = vec![0usize; net.num_nodes];
    let mut battery_xor = vec![0usize; net.num_nodes];
    for (b, battery) in challenge.batteries.iter().enumerate() {
        if battery.node >= net.num_nodes {
            return owners;
        }
        counts[battery.node] += 1;
        battery_xor[battery.node] ^= b;
    }
    let mut entered = vec![usize::MAX; net.num_nodes];
    let mut low = vec![usize::MAX; net.num_nodes];
    let mut timer = 0usize;
    local_bridge_visit(
        net.slack_bus, usize::MAX, &adjacency, &counts, &battery_xor,
        &mut entered, &mut low, &mut timer, &mut owners,
    );
    if entered.iter().any(|&t| t == usize::MAX) {
        owners.fill(None);
    }
    owners
}

fn local_bridge_visit(
    node: usize,
    parent_line: usize,
    adjacency: &[Vec<(usize, usize)>],
    counts: &[usize],
    battery_xor: &[usize],
    entered: &mut [usize],
    low: &mut [usize],
    timer: &mut usize,
    owners: &mut [Option<usize>],
) -> (usize, usize) {
    entered[node] = *timer;
    low[node] = *timer;
    *timer += 1;
    let mut count = counts[node];
    let mut owner = battery_xor[node];
    for &(next, line) in adjacency[node].iter() {
        if line == parent_line {
            continue;
        }
        if entered[next] == usize::MAX {
            let (child_count, child_owner) = local_bridge_visit(
                next, line, adjacency, counts, battery_xor,
                entered, low, timer, owners,
            );
            let child_low = low[next];
            low[node] = low[node].min(child_low);
            if child_low > entered[node] && child_count == 1 {
                owners[line] = Some(child_owner);
            }
            count += child_count;
            owner ^= child_owner;
        } else {
            let next_time = entered[next];
            low[node] = low[node].min(next_time);
        }
    }
    (count, owner)
}

#[inline]
fn cached_exogenous_flows(
    challenge: &Challenge,
    time_step: usize,
    injections: &[f64],
    cache: Option<&Mutex<ExogenousFlowCache>>,
) -> Vec<f64> {
    let cache = match cache {
        Some(cache) => cache,
        None => return challenge.network.compute_flows(injections),
    };
    let mut cache = cache.lock().unwrap();
    let entries = &mut cache.entries[time_step];
    for (input, flows) in entries.iter() {
        if input.len() == injections.len()
            && input.iter().zip(injections.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return flows.clone();
        }
    }
    let flows = challenge.network.compute_flows(injections);
    entries.push((injections.to_vec(), flows.clone()));
    flows
}

fn certify_local_bounds(
    challenge: &Challenge,
    state: &State,
    sens: &[Vec<f64>],
    base: &[f64],
    margin: f64,
    bridges: &[Option<usize>],
) -> Option<LocalBoundPresolve> {
    let n_b = challenge.num_batteries;
    if bridges.len() != sens.len()
        || base.len() != sens.len()
        || state.action_bounds.len() != n_b
        || !margin.is_finite()
        || margin < 0.0
        || state.action_bounds.iter().any(|&(lo, hi)| {
            !lo.is_finite() || !hi.is_finite() || lo > 0.0 || hi < 0.0 || lo > hi
        })
    {
        return None;
    }
    let mut local = LocalBoundPresolve {
        bounds: state.action_bounds.clone(),
        certified: vec![false; sens.len()],
        sources: vec![[None; 2]; n_b],
    };
    for (l, &owner) in bridges.iter().enumerate() {
        let b = match owner {
            Some(b) if b < n_b => b,
            _ => continue,
        };
        let limit = challenge.network.flow_limits[l];
        let a = sens[l][b];
        if !limit.is_finite() || limit <= 1e-6 || !base[l].is_finite()
            || !a.is_finite() || a.abs() <= EPS
        {
            continue;
        }
        let physical = state.action_bounds[b];
        let scale = 1.0 + limit.abs() + base[l].abs()
            + a.abs() * physical.0.abs().max(physical.1.abs());
        let roundoff = 64.0 * f64::EPSILON
            * ((n_b + challenge.network.num_nodes + 1) as f64) * scale;
        let mut residual_lo = 0.0f64;
        let mut residual_hi = 0.0f64;
        let mut valid = roundoff.is_finite() && roundoff > 0.0;
        for j in 0..n_b {
            if j == b {
                continue;
            }
            let (lo, hi) = state.action_bounds[j];
            let coefficient = sens[l][j];
            let x = coefficient * lo;
            let y = coefficient * hi;
            if !coefficient.is_finite() || !x.is_finite() || !y.is_finite() {
                valid = false;
                break;
            }
            residual_lo += x.min(y);
            residual_hi += x.max(y);
        }
        if !valid || !residual_lo.is_finite() || !residual_hi.is_finite()
            || residual_lo.abs().max(residual_hi.abs()) > roundoff
        {
            continue;
        }
        let lower = -limit - base[l] + margin - residual_lo + roundoff;
        let upper = limit - base[l] - margin - residual_hi - roundoff;
        if !lower.is_finite() || !upper.is_finite() || lower > 0.0 || upper < 0.0 {
            continue;
        }
        let x = lower / a;
        let y = upper / a;
        let lo = x.min(y);
        let hi = x.max(y);
        let action_tol = 2.0 * roundoff / a.abs();
        if !lo.is_finite() || !hi.is_finite() || !action_tol.is_finite()
            || lo > 0.0 || hi < 0.0 || lo > hi
        {
            continue;
        }
        local.certified[l] = true;
        // Strict updates assign exact network ties to the first line.
        // A physical bound reached first receives no network multiplier.
        if lo > local.bounds[b].0 {
            local.bounds[b].0 = lo;
            local.sources[b][0] = if lo > physical.0 + action_tol {
                Some((l, a < 0.0))
            } else {
                None
            };
        }
        if hi < local.bounds[b].1 {
            local.bounds[b].1 = hi;
            local.sources[b][1] = if hi < physical.1 - action_tol {
                Some((l, a > 0.0))
            } else {
                None
            };
        }
    }
    if local.certified.iter().any(|&certified| certified) {
        Some(local)
    } else {
        None
    }
}

fn compute_flows(challenge: &Challenge, state: &State, action: &[f64]) -> Vec<f64> {
    let injections = challenge.compute_total_injections(state, action);
    challenge.network.compute_flows(&injections)
}

fn is_flow_feasible(challenge: &Challenge, state: &State, action: &[f64]) -> bool {
    let _phase = f74_guard(8);
    f74_note(9, 1);
    if super::ordered_flows::mode() & 1 != 0 {return super::ordered_flows::feasible(challenge,state,action,EPS_FLOW);}
    let flows = compute_flows(challenge, state, action);
    challenge.network.verify_flows(&flows).is_ok()
}

#[inline]
fn flows_within_limits(flows: &[f64], limits: &[f64]) -> bool {
    for l in 0..flows.len() {
        if flows[l].abs() - limits[l] > EPS_FLOW * limits[l] {
            return false;
        }
    }
    true
}

#[inline]
fn sens_flow_feasible(
    challenge: &Challenge,
    sens: &[Vec<f64>],
    base_flows: &[f64],
    action: &[f64],
) -> bool {
    let limits = &challenge.network.flow_limits;
    for l in 0..sens.len() {
        let f = line_flow(&sens[l], action, base_flows[l]);
        if f.abs() - limits[l] > EPS_FLOW * limits[l] {
            return false;
        }
    }
    true
}

#[inline]
fn plan_price(challenge: &Challenge, pt: Option<&[Vec<f64>]>, t: usize, node: usize) -> f64 {
    match pt {
        Some(p) => p[t][node],
        None => challenge.market.day_ahead_prices[t][node],
    }
}

fn clamp_to_bounds(action: &mut [f64], bounds: &[(f64, f64)]) {
    for (a, &(lo, hi)) in action.iter_mut().zip(bounds.iter()) {
        if *a < lo {
            *a = lo;
        }
        if *a > hi {
            *a = hi;
        }
    }
}

fn edge_sized_fraction(edge: f64, price_band: f64) -> f64 {
    if edge <= 0.0 {
        0.0
    } else {
        let normalized = edge / price_band.max(5.0);
        (0.35 + 0.65 * normalized).clamp(0.35, 1.0)
    }
}

fn relative_soc_pressure(battery: &Battery, soc: f64) -> f64 {
    let span = (battery.soc_max_mwh - battery.soc_min_mwh).max(1e-9);
    ((soc - battery.soc_min_mwh) / span).clamp(0.0, 1.0)
}

#[derive(Clone)]
struct RtHistory {
    num_nodes: usize,
    values: Vec<Vec<f64>>,
    residuals: Vec<Vec<f64>>,
}

static RT_HISTORY: OnceLock<Mutex<RtHistory>> = OnceLock::new();

fn history_lock() -> &'static Mutex<RtHistory> {
    RT_HISTORY.get_or_init(|| {
        Mutex::new(RtHistory {
            num_nodes: 0,
            values: Vec::new(),
            residuals: Vec::new(),
        })
    })
}

fn iter_pool() -> &'static Mutex<i64> {
    static POOL: OnceLock<Mutex<i64>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(0))
}

#[inline(always)]
fn iter_pool_reset() {
    *iter_pool().lock().unwrap() = 0;
}

#[inline(always)]
fn iter_pool_claim(max: i64) -> i64 {
    let mut g = iter_pool().lock().unwrap();
    let take = (*g).min(max).max(0);
    *g -= take;
    take
}

#[inline(always)]
fn iter_pool_donate(savings: i64) {
    if savings > 0 {
        *iter_pool().lock().unwrap() += savings;
    }
}

fn percentile(sorted: &[f64], numerator: usize, denominator: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) * numerator) / denominator;
    sorted[idx]
}

#[derive(Clone)]
struct BatteryDP {
    soc_lo: f64,
    soc_step_inv: f64,
    levels: usize,
    values: Vec<Vec<f64>>,
    use_shift: bool,
    curv_coef: f64,
    ordered: Vec<ordered_actions::Shape>,
}

#[inline(always)]
fn dp_eval_future(dp: &BatteryDP, t_next: usize, soc: f64) -> f64 {
    let t = t_next.min(dp.values.len() - 1);
    if dp.levels == 0 {
        dp.values[t][0] + dp.values[t][1] * soc + dp.values[t][2] * soc * soc
    } else if dp.use_shift {
        interp_value_q(&dp.values[t], soc, dp.soc_lo, dp.soc_step_inv, dp.levels - 1, dp.curv_coef)
    } else {
        interp_value(&dp.values[t], soc, dp.soc_lo, dp.soc_step_inv, dp.levels - 1)
    }
}

fn immediate_profit(battery: &Battery, action: f64, price: f64) -> f64 {
    let throughput = action.abs() * DELTA_T;
    action * price * DELTA_T
        - KAPPA_TX * throughput
        - KAPPA_DEG * (throughput / battery.capacity_mwh).powi(2)
}

fn interp_value(values: &[f64], soc: f64, lo: f64, step_inv: f64, last: usize) -> f64 {
    let values = &values[..=last];
    let pos = ((soc - lo) * step_inv).clamp(0.0, last as f64);
    let low = (pos as usize).min(last);
    let high = (low + 1).min(last);
    let alpha = pos - low as f64;
    values[low] * (1.0 - alpha) + values[high] * alpha
}

#[inline(always)]
fn interp_value_q(values: &[f64], soc: f64, lo: f64, step_inv: f64, last: usize, curv_coef: f64) -> f64 {
    let values = &values[..=last];
    let pos = ((soc - lo) * step_inv).clamp(0.0, last as f64);
    let low = (pos as usize).min(last);
    let high = (low + 1).min(last);
    let alpha = pos - low as f64;
    let linear = values[low] * (1.0 - alpha) + values[high] * alpha;
    let h2 = (high + 1).min(last);
    let d2v = values[h2] - 2.0 * values[high] + values[low];
    let on = if high < last { 1.0 } else { 0.0 };
    linear + on * (alpha * (alpha - 1.0) * curv_coef * d2v)
}

struct GridMemo {
    keys: Vec<(u64, u64, usize, u8)>,
    grids: Vec<Vec<f64>>,
    used: Vec<bool>,
    count: usize,
}

const GRID_MEMO_SLOTS: usize = 8192;

fn grid_memo() -> &'static Mutex<GridMemo> {
    static MEMO: OnceLock<Mutex<GridMemo>> = OnceLock::new();
    MEMO.get_or_init(|| {
        Mutex::new(GridMemo {
            keys: vec![(0, 0, 0, 0); GRID_MEMO_SLOTS],
            grids: vec![Vec::new(); GRID_MEMO_SLOTS],
            used: vec![false; GRID_MEMO_SLOTS],
            count: 0,
        })
    })
}

fn adaptive_action_grid(
    battery: &Battery,
    charge_max: f64,
    discharge_min: f64,
    price: f64,
    levels: usize,
) -> Vec<f64> {
    if levels < 3 {
        return vec![0.0];
    }
    let flags = ((price > discharge_min) as u8) | (((price < charge_max) as u8) << 1);
    let key = (battery.power_charge_mw.to_bits(), battery.power_discharge_mw.to_bits(), levels, flags);
    let h = (key.0 ^ key.1.rotate_left(21) ^ (key.2 as u64).rotate_left(42) ^ ((key.3 as u64) << 60))
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut slot = (h >> 51) as usize & (GRID_MEMO_SLOTS - 1);
    let mut memo = grid_memo().lock().unwrap();
    for _ in 0..GRID_MEMO_SLOTS {
        if !memo.used[slot] {
            break;
        }
        if memo.keys[slot] == key {
            return memo.grids[slot].clone();
        }
        slot = (slot + 1) & (GRID_MEMO_SLOTS - 1);
    }
    let grid = adaptive_action_grid_uncached(battery, charge_max, discharge_min, price, levels);
    if !memo.used[slot] && memo.count < GRID_MEMO_SLOTS / 2 {
        memo.used[slot] = true;
        memo.keys[slot] = key;
        memo.grids[slot] = grid.clone();
        memo.count += 1;
    }
    grid
}

fn adaptive_action_grid_uncached(
    battery: &Battery,
    charge_max: f64,
    discharge_min: f64,
    price: f64,
    levels: usize,
) -> Vec<f64> {
    if levels < 3 {
        return vec![0.0];
    }

    let mut actions = Vec::new();
    let base_charge = -battery.power_charge_mw;
    let base_discharge = battery.power_discharge_mw;

    actions.push(base_charge);
    actions.push(0.0);
    actions.push(base_discharge);

    let in_discharge_region = price > discharge_min;
    let in_charge_region = price < charge_max;

    let mut discharge_points = Vec::new();
    let mut charge_points = Vec::new();

    if in_discharge_region {
        let discharge_levels = (levels as f64 * 0.6).round() as usize;
        for i in 1..discharge_levels {
            let frac = i as f64 / (discharge_levels as f64);
            discharge_points.push(frac * base_discharge);
        }
    }

    if in_charge_region {
        let charge_levels = (levels as f64 * 0.6).round() as usize;
        for i in 1..charge_levels {
            let frac = i as f64 / (charge_levels as f64);
            charge_points.push(-frac * battery.power_charge_mw);
        }
    }

    let total_points = actions.len() + discharge_points.len() + charge_points.len();
    if total_points < levels {
        let remaining = levels - total_points;
        for i in 1..remaining {
            let frac = -1.0 + 2.0 * (i as f64) / ((remaining - 1) as f64);
            let action = if frac >= 0.0 {
                frac * base_discharge
            } else {
                frac * battery.power_charge_mw
            };
            actions.push(action);
        }
    }

    actions.extend(discharge_points);
    actions.extend(charge_points);

    actions.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    actions.dedup_by(|a, b| (*a - *b).abs() < EPS);

    if actions.len() > levels {
        let mut kept = vec![base_charge, 0.0, base_discharge];
        let mut candidates: Vec<(f64, f64)> = actions
            .iter()
            .filter(|&&a| ![base_charge, 0.0, base_discharge].contains(&a))
            .map(|&a| (a, (a - if price > discharge_min { base_discharge } else if price < charge_max { base_charge } else { 0.0 }).abs()))
            .collect();
        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        kept.extend(candidates.iter().take(levels - 3).map(|(a, _)| *a));
        kept.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        kept.dedup_by(|a, b| (*a - *b).abs() < EPS);
        kept
    } else {
        actions
    }
}

fn compute_action_bounds(battery: &Battery, soc: f64) -> (f64, f64) {
    let dt = DELTA_T;

    let headroom = (battery.soc_max_mwh - soc).max(0.0);
    let available = (soc - battery.soc_min_mwh).max(0.0);

    let max_charge_from_soc = if battery.efficiency_charge > 0.0 {
        headroom / (battery.efficiency_charge * dt)
    } else {
        0.0
    };
    let max_discharge_from_soc = if battery.efficiency_discharge > 0.0 {
        available * battery.efficiency_discharge / dt
    } else {
        0.0
    };

    let max_charge = max_charge_from_soc.min(battery.power_charge_mw).max(0.0);
    let max_discharge = max_discharge_from_soc.min(battery.power_discharge_mw).max(0.0);

    (-max_charge, max_discharge)
}

#[inline(always)]
fn sqdp_side_gain(linear: f64, quadratic: f64, inv_neg_twice_q: f64, bound: f64) -> Option<f64> {
    if !linear.is_finite() || !bound.is_finite() {
        return None;
    }
    if bound.abs() <= 1e-9
        || (bound > 0.0 && linear <= 0.0)
        || (bound < 0.0 && linear >= 0.0)
    {
        return Some(0.0);
    }
    let edge_derivative = linear + 2.0 * quadratic * bound;
    if !edge_derivative.is_finite() {
        return None;
    }
    let action = if (bound > 0.0 && edge_derivative >= 0.0)
        || (bound < 0.0 && edge_derivative <= 0.0)
    {
        bound
    } else {
        (linear * inv_neg_twice_q).clamp(bound.min(0.0), bound.max(0.0))
    };
    let gain = action * (linear + quadratic * action);
    if gain.is_finite() {
        Some(gain.max(0.0))
    } else {
        None
    }
}

fn build_battery_sqdp(
    battery: &Battery,
    da_at_node: &[f64],
    num_steps: usize,
    sigma: f64,
    p_jump: f64,
    mean_pareto: f64,
    second_pareto: f64,
    sqdp_gain_backup: bool,
) -> BatteryDP {
    let soc_lo_b = battery.soc_min_mwh;
    let soc_hi_b = battery.soc_max_mwh;
    let soc_mid = 0.5 * (soc_lo_b + soc_hi_b);
    let half_span = (soc_hi_b - soc_lo_b) * 0.5;

    const S_NORM: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let soc_samples: [f64; 5] = [
        soc_mid + S_NORM[0] * half_span,
        soc_mid + S_NORM[1] * half_span,
        soc_mid + S_NORM[2] * half_span,
        soc_mid + S_NORM[3] * half_span,
        soc_mid + S_NORM[4] * half_span,
    ];

    let dt = DELTA_T;
    let eta_c = ETA_CHARGE;
    let eta_d = ETA_DISCHARGE;
    let cap2 = (battery.capacity_mwh * battery.capacity_mwh).max(1e-9);

    let w_jump = p_jump.clamp(0.0, 1.0);
    let w_normal = (1.0 - w_jump).max(0.0);
    let w_low_p = 0.5 * w_normal;
    let w_high_p = 0.5 * w_normal;
    let jump_floor = 1.0_f64;
    let jump_ceiling = if second_pareto.is_finite()
        && mean_pareto.is_finite()
        && mean_pareto > jump_floor + EPS
    {
        ((second_pareto - mean_pareto * jump_floor) / (mean_pareto - jump_floor))
            .max(mean_pareto)
            .min(80.0)
    } else {
        mean_pareto.max(jump_floor).min(80.0)
    };
    let w_jump_high = if jump_ceiling > jump_floor + EPS {
        w_jump * ((mean_pareto - jump_floor) / (jump_ceiling - jump_floor)).clamp(0.0, 1.0)
    } else { 0.0 };
    let w_jump_low = w_jump - w_jump_high;

    let mut values: Vec<Vec<f64>> = vec![vec![0.0_f64; 3]; num_steps + 1];
    let mut shape_safe_suffix = sqdp_gain_backup;

    for t in (0..num_steps).rev() {
        let da = da_at_node[t];
        let price_low = da * (1.0 - sigma);
        let price_high = da * (1.0 + sigma);
        let price_jump_low = da * (1.0 + jump_floor);
        let price_jump_high = da * (1.0 + jump_ceiling);

        let prices = [price_low, price_high, price_jump_low, price_jump_high];
        let weights = [w_low_p, w_high_p, w_jump_low, w_jump_high];
        shape_safe_suffix = shape_safe_suffix
            && prices.iter().all(|p| p.is_finite() && *p >= KAPPA_TX);

        let alpha_f = values[t + 1][0];
        let beta_f = values[t + 1][1];
        let gamma_f = values[t + 1][2];

        let c2 = dt * dt * (gamma_f / (eta_d * eta_d) - KAPPA_DEG / cap2);
        let d2 = dt * dt * (gamma_f * eta_c * eta_c - KAPPA_DEG / cap2);
        let use_gain = sqdp_gain_backup
            && c2.is_finite()
            && d2.is_finite()
            && c2 < -1e-12
            && d2 < -1e-12
            && battery.efficiency_charge == eta_c
            && battery.efficiency_discharge == eta_d;
        let c2_inv = if use_gain { -0.5 / c2 } else { 0.0 };
        let d2_inv = if use_gain { -0.5 / d2 } else { 0.0 };

        let mut v_samples = [0.0_f64; 5];
        for k in 0..5 {
            let soc = soc_samples[k];
            let (lo, hi) = compute_action_bounds(battery, soc);
            let mut v_total = 0.0_f64;
            let zero_value = alpha_f + beta_f * soc + gamma_f * soc * soc;
            let future_slope = beta_f + 2.0 * gamma_f * soc;
            let gain_soc_ok = use_gain
                && lo <= 0.0
                && hi >= 0.0
                && soc >= battery.soc_min_mwh
                && soc <= battery.soc_max_mwh
                && soc + eta_c * (-lo) * dt <= battery.soc_max_mwh
                && soc - hi * dt / eta_d >= battery.soc_min_mwh
                && zero_value.is_finite()
                && future_slope.is_finite();

            for pi in 0..4 {
                let weight = weights[pi];
                if weight < 1e-12 { continue; }
                let price = prices[pi];

                if gain_soc_ok {
                    let discharge_linear = dt * (price - KAPPA_TX - future_slope / eta_d);
                    let charge_linear = dt * (price + KAPPA_TX - eta_c * future_slope);
                    if let (Some(discharge_gain), Some(charge_gain)) = (
                        sqdp_side_gain(discharge_linear, c2, c2_inv, hi),
                        sqdp_side_gain(charge_linear, d2, d2_inv, lo),
                    ) {
                        let value = zero_value + discharge_gain.max(charge_gain);
                        if value.is_finite() {
                            v_total += weight * value;
                            continue;
                        }
                    }
                }

                let mut best = f64::NEG_INFINITY;

                {
                    let sn = battery.apply_action_to_soc(0.0, soc);
                    let v = alpha_f + beta_f * sn + gamma_f * sn * sn;
                    if v > best { best = v; }
                }

                if hi > 1e-9 {
                    let c1 = dt * (price - KAPPA_TX - (beta_f + 2.0 * gamma_f * soc) / eta_d);
                    let a_opt = if c2 < -1e-12 {
                        (-c1 / (2.0 * c2)).clamp(0.0_f64.max(lo), hi)
                    } else {
                        if c1 > 0.0 { hi } else { 0.0_f64.max(lo) }
                    };
                    for &a in &[a_opt, hi] {
                        let sn = battery.apply_action_to_soc(a, soc);
                        let v = immediate_profit(battery, a, price)
                            + alpha_f + beta_f * sn + gamma_f * sn * sn;
                        if v > best { best = v; }
                    }
                }

                if lo < -1e-9 {
                    let d1 = dt * (price + KAPPA_TX - eta_c * (beta_f + 2.0 * gamma_f * soc));
                    let a_opt = if d2 < -1e-12 {
                        (-d1 / (2.0 * d2)).clamp(lo, 0.0_f64.min(hi))
                    } else {
                        if d1 < 0.0 { lo } else { 0.0_f64.min(hi) }
                    };
                    for &a in &[a_opt, lo] {
                        let sn = battery.apply_action_to_soc(a, soc);
                        let v = immediate_profit(battery, a, price)
                            + alpha_f + beta_f * sn + gamma_f * sn * sn;
                        if v > best { best = v; }
                    }
                }

                v_total += weight * best;
            }
            v_samples[k] = v_total;
        }

        let sv: f64  = v_samples.iter().sum();
        let ssv: f64 = S_NORM.iter().zip(v_samples.iter()).map(|(&s, &v)| s * v).sum();
        let s2v: f64 = S_NORM.iter().zip(v_samples.iter()).map(|(&s, &v)| s * s * v).sum();

        let mut gamma_n = (5.0 * s2v - 2.5 * sv) / 4.375;
        let mut beta_n = ssv / 2.5;
        let mut alpha_n = (sv - 2.5 * gamma_n) / 5.0;

        if shape_safe_suffix
            && gamma_n.is_finite()
            && beta_n.is_finite()
            && alpha_n.is_finite()
            && (gamma_n > 0.0 || beta_n + 2.0 * gamma_n < 0.0)
        {
            let flat_beta = beta_n.max(0.0);
            let edge_gamma =
                ((s2v - 2.0 * ssv - 0.5 * sv) / 10.875).min(0.0);
            let flat_reduction = 2.5 * flat_beta * flat_beta;
            let edge_reduction = 10.875 * edge_gamma * edge_gamma;
            if flat_reduction.is_finite() && edge_reduction.is_finite() {
                if edge_reduction > flat_reduction {
                    gamma_n = edge_gamma;
                    beta_n = -2.0 * edge_gamma;
                    alpha_n = (sv - 2.5 * edge_gamma) / 5.0;
                } else {
                    gamma_n = 0.0;
                    beta_n = flat_beta;
                    alpha_n = sv / 5.0;
                }
            }
        }

        let hs = half_span;
        if hs < 1e-9 {
            values[t] = vec![v_samples[2], 0.0, 0.0];
        } else {
            let hs2 = hs * hs;
            let gamma_p = gamma_n / hs2;
            let beta_p  = beta_n / hs - 2.0 * gamma_p * soc_mid;
            let alpha_p = alpha_n - beta_n * soc_mid / hs + gamma_n * soc_mid * soc_mid / hs2;
            values[t] = vec![alpha_p, beta_p, gamma_p];
        }
    }

    BatteryDP { soc_lo: 0.0, soc_step_inv: 0.0, levels: 0, values, use_shift: false, curv_coef: 0.5, ordered: Vec::new() }
}

// A grid-cell average of the analytical marginal-value backup in
// Zheng, Jaworski, and Xu, arXiv:2108.06000. Movement is measured in SOC cells.
struct WaterDpScratch {
    slopes: Vec<f64>,
    buy_gain: Vec<f64>,
    sell_gain: Vec<f64>,
    buy_prefix: Vec<f64>,
    sell_prefix: Vec<f64>,
    pools: Vec<(f64, usize)>,
}

impl WaterDpScratch {
    fn new(cells: usize) -> Self {
        Self {
            slopes: vec![0.0; cells],
            buy_gain: vec![0.0; cells],
            sell_gain: vec![0.0; cells],
            buy_prefix: vec![0.0; cells + 1],
            sell_prefix: vec![0.0; cells + 1],
            pools: Vec::with_capacity(cells),
        }
    }

    fn backup(
        &mut self,
        next: &[f64],
        current: &mut [f64],
        offers: &[(f64, f64, f64)],
        step: f64,
        charge: f64,
        discharge: f64,
    ) {
        let cells = self.slopes.len();
        let inv_step = step.recip();
        for (j, slope) in self.slopes.iter_mut().enumerate() {
            *slope = (next[j + 1] - next[j]) * inv_step;
        }
        self.buy_gain.fill(0.0);
        self.sell_gain.fill(0.0);

        let mut crossed = false;
        for &(buy, sell, weight) in offers {
            if weight <= 0.0 {
                continue;
            }
            if buy < sell {
                crossed = true;
                continue;
            }
            for ((b, s), &slope) in self.buy_gain.iter_mut().zip(&mut self.sell_gain).zip(&self.slopes) {
                *b += weight * (slope - buy).max(0.0);
                *s += weight * (sell - slope).max(0.0);
            }
        }

        let charge = charge.clamp(0.0, cells as f64);
        let discharge = discharge.clamp(0.0, cells as f64);
        let a = charge as usize;
        let b = discharge as usize;
        let fa = charge - a as f64;
        let fb = discharge - b as f64;
        let shift_buy = |j: usize| self.buy_gain.get(j).copied().unwrap_or(0.0);
        let shift_sell = |j: Option<usize>| {
            j.and_then(|k| self.sell_gain.get(k).copied()).unwrap_or(0.0)
        };

        let initial_gain = self.buy_gain[..a].iter().sum::<f64>() + fa * shift_buy(a);
        current[0] = next[0] + step * initial_gain;
        for j in 0..cells {
            // A shift by a fractional cell integrates both overlapped segments.
            // Outside the SOC range, the corresponding action is saturated.
            let up = (1.0 - fa) * shift_buy(j + a) + fa * shift_buy(j + a + 1);
            let down = (1.0 - fb) * shift_sell(j.checked_sub(b))
                + fb * shift_sell(j.checked_sub(b + 1));
            let slope = self.slopes[j] - self.buy_gain[j] + up + self.sell_gain[j] - down;
            current[j + 1] = current[j] + step * slope;
        }

        if crossed {
            // For crossing quotes (possible at negative prices), each direction
            // independently has an optimal interval. Take only one direction.
            for &(buy, sell, weight) in offers {
                if weight <= 0.0 || buy >= sell {
                    continue;
                }
                for (j, &slope) in self.slopes.iter().enumerate() {
                    self.buy_prefix[j + 1] = self.buy_prefix[j] + (slope - buy).max(0.0);
                    self.sell_prefix[j + 1] = self.sell_prefix[j] + (sell - slope).max(0.0);
                }
                for (j, value) in current.iter_mut().enumerate() {
                    let up = (j + a).min(cells);
                    let dn = j.saturating_sub(b);
                    let buy_edge = self.buy_prefix[up]
                        + fa * (self.buy_prefix[(up + 1).min(cells)] - self.buy_prefix[up]);
                    let sell_edge = self.sell_prefix[dn]
                        - fb * (self.sell_prefix[dn] - self.sell_prefix[dn.saturating_sub(1)]);
                    let buy_gain = buy_edge - self.buy_prefix[j];
                    let sell_gain = self.sell_prefix[j] - sell_edge;
                    *value += step * weight * buy_gain.max(sell_gain);
                }
            }
        }
    }

    fn concave_envelope(&mut self, values: &mut [f64]) {
        if super::ordered_flows::mode() & 2 != 0 && values.windows(3).all(|v|v[1]-v[0]>=v[2]-v[1]){return;}
        self.pools.clear();
        for pair in values.windows(2) {
            self.pools.push((pair[1] - pair[0], 1));
            while self.pools.len() >= 2 {
                let right = self.pools.len() - 1;
                let (l_sum, l_count) = self.pools[right - 1];
                let (r_sum, r_count) = self.pools[right];
                if l_sum / l_count as f64 >= r_sum / r_count as f64 {
                    break;
                }
                self.pools[right - 1] = (l_sum + r_sum, l_count + r_count);
                self.pools.pop();
            }
        }
        let mut index = 0;
        for &(sum, count) in &self.pools {
            // Keep the original endpoints of each pooled interval.
            if count > 1 {
                let base = values[index];
                let step = sum / count as f64;
                for k in 1..count {
                    values[index + k] = base + k as f64 * step;
                }
            }
            index += count;
        }
    }
}

fn build_battery_water_dp(
    battery: &Battery,
    der: Option<&[[f64; 2]]>,
    dir_adj: Option<&[[f64; 2]]>,
    da_at_node: &[f64],
    num_steps: usize,
    scenarios: &[(f64, f64)],
    market: Option<&conditional_market::PriceCurve>,
    gaussian_states: usize,
    fleet_soc_norm: f64,
    hp: &Hyperparameters,
) -> BatteryDP {
    let _phase = sp69_guard(12);
    let levels = hp.dp_soc_levels;
    let cells = levels - 1;
    let soc_lo = battery.soc_min_mwh;
    let step = (battery.soc_max_mwh - soc_lo) / cells as f64;
    let step_inv = step.recip();
    let eta_c = battery.efficiency_charge;
    let eta_d = battery.efficiency_discharge;
    let max_charge = battery.power_charge_mw * DELTA_T * eta_c * step_inv;
    let max_discharge = battery.power_discharge_mw * DELTA_T / eta_d * step_inv;
    let mut values = vec![vec![0.0; levels]; num_steps + 1];
    let mut scratch = WaterDpScratch::new(cells);
    let mut offers = vec![(0.0, 0.0, 0.0); scenarios.len()];
    let forecast_at = |forecast: Option<&[[f64; 2]]>, t: usize, fallback: [f64; 2]| {
        forecast.filter(|f| !f.is_empty()).map_or(fallback, |f| f[t.min(f.len() - 1)])
    };
    for t in (0..num_steps).rev() {
        let [scale_c, scale_d] = forecast_at(der, t, [1.0; 2]);
        let [adj_c, adj_d] = forecast_at(dir_adj, t, [0.0; 2]);
        for (k,(offer, &(multiplier, weight))) in offers.iter_mut().zip(scenarios).enumerate() {
            let price = market.map_or(da_at_node[t] * multiplier, |law| law.price(t,da_at_node[t],multiplier,k>=gaussian_states));
            *offer = (
                (price + adj_c + KAPPA_TX) / eta_c,
                (price + adj_d - KAPPA_TX) * eta_d,
                weight,
            );
        }
        let (head, tail) = values.split_at_mut(t + 1);
        let current = &mut head[t];
        // Ignore the small quadratic degradation here. Online profit and
        // feasibility keep the challenge's original model.
        scratch.backup(
            &tail[0], current, &offers, step,
            max_charge * scale_c.clamp(0.0, 1.0),
            max_discharge * scale_d.clamp(0.0, 1.0),
        );
        if hp.use_aggregate_reg && hp.agg_reg_lambda > 0.0 {
            for (j, value) in current.iter_mut().enumerate() {
                let diff = j as f64 / cells as f64 - fleet_soc_norm;
                *value -= hp.agg_reg_lambda * diff * diff;
            }
        }
        // When the buy/sell envelope introduces a convex kink, restore
        // concavity before passing the table to the preceding stage or LP.
        if current.windows(3).any(|v| v[2] - v[1] > (v[1] - v[0]) + 1e-9) {
            scratch.concave_envelope(current);
        }
    }

    let ordered = if hp.search_ordered_dp {
        values.iter().map(|row| ordered_actions::shape(row)).collect()
    } else {
        Vec::new()
    };
    BatteryDP {
        ordered,
        soc_lo,
        soc_step_inv: step_inv,
        levels,
        values,
        use_shift: false,
        curv_coef: 0.0,
    }
}

fn build_battery_dp(
    battery: &Battery,
    der: Option<&[[f64; 2]]>,
    dir_adj: Option<&[[f64; 2]]>,
    da_at_node: &[f64],
    num_steps: usize,
    sigma: f64,
    p_jump: f64,
    mean_pareto: f64,
    second_pareto: f64,
    fleet_soc_norm: f64,
    hp: &Hyperparameters,
    sqdp_gain_backup: bool,
) -> BatteryDP {
    if hp.dp_power_scale > 0.0 && hp.dp_power_scale < 1.0 {
        let mut bd = battery.clone();
        bd.power_charge_mw *= hp.dp_power_scale;
        bd.power_discharge_mw *= if hp.dp_power_scale_dis > 0.0 { hp.dp_power_scale_dis.min(1.0) } else { hp.dp_power_scale };
        let mut h2 = *hp;
        h2.dp_power_scale = 0.0;
        return build_battery_dp(
            &bd, der, dir_adj, da_at_node, num_steps, sigma, p_jump, mean_pareto, second_pareto,
            fleet_soc_norm, &h2, sqdp_gain_backup,
        );
    }
    let water_dp = hp.search_water_dp != 0
        && battery.soc_max_mwh > battery.soc_min_mwh
        && battery.efficiency_charge > 0.0
        && battery.efficiency_discharge > 0.0;
    if hp.use_sqdp && !water_dp {
        return build_battery_sqdp(
            battery, da_at_node, num_steps, sigma, p_jump, mean_pareto, second_pareto,
            sqdp_gain_backup,
        );
    }
    let w_jump = p_jump.clamp(0.0, 1.0);
    let w_normal = (1.0 - w_jump).max(0.0);
    let w_low = 0.5 * w_normal;
    let w_high = 0.5 * w_normal;
    let jump_floor = 1.0_f64;
    let jump_ceiling = if second_pareto.is_finite()
        && mean_pareto.is_finite()
        && mean_pareto > jump_floor + EPS
    {
        ((second_pareto - mean_pareto * jump_floor) / (mean_pareto - jump_floor))
            .max(mean_pareto)
            .min(80.0)
    } else {
        mean_pareto.max(jump_floor).min(80.0)
    };
    let w_jump_high = if jump_ceiling > jump_floor + EPS {
        w_jump * ((mean_pareto - jump_floor) / (jump_ceiling - jump_floor)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let w_jump_low = w_jump - w_jump_high;

    let eta_rt = ETA_CHARGE * ETA_DISCHARGE;
    let friction = 2.0 * KAPPA_TX;

    let gh: Vec<(f64, f64)> = match hp.dp_gh_points {
        3 => vec![(-1.7320508075688772, 1.0 / 6.0), (0.0, 2.0 / 3.0), (1.7320508075688772, 1.0 / 6.0)],
        5 => vec![
            (-2.8569700138728056, 0.011257411327720691),
            (-1.3556261799742657, 0.22207592200561266),
            (0.0, 0.5333333333333333),
            (1.3556261799742657, 0.22207592200561266),
            (2.8569700138728056, 0.011257411327720691),
        ],
        7 => vec![
            (-3.7504397177257425, 0.0005482688559722184),
            (-2.366759410734541, 0.030757123967586496),
            (-1.1544053947399682, 0.2401231786050127),
            (0.0, 0.45714285714285713),
            (1.1544053947399682, 0.2401231786050127),
            (2.366759410734541, 0.030757123967586496),
            (3.7504397177257425, 0.0005482688559722184),
        ],
        _ => Vec::new(),
    };
    let mut scen: Vec<(f64, f64)> = Vec::new();
    if !gh.is_empty() {
        for &(z, w) in gh.iter() {
            scen.push((1.0 + sigma * z, w_normal * w));
        }
        let nb = hp.dp_jump_bins;
        let a = if mean_pareto > 1.0 { mean_pareto / (mean_pareto - 1.0) } else { 0.0 };
        if hp.search_tail_quantile > 0.0 && a > 1.0 {
            // Preserve expected jump size but use the market-law mass on
            // either side of the split, instead of inventing atom masses to
            // match the second moment of a heavy-tailed distribution.
            let q = hp.search_tail_quantile;
            let high_mass = 1.0 - q;
            let high_mean = mean_pareto * high_mass.powf(-1.0 / a);
            let low_mean = (mean_pareto - high_mass * high_mean) / q;
            scen.push((1.0 + low_mean, w_jump * q));
            scen.push((1.0 + high_mean, w_jump * high_mass));
        } else if nb >= 2 && a > 1.0 {
            let mut edges: Vec<f64> = vec![0.0];
            for k in 1..nb {
                edges.push(1.0 - 0.5_f64.powi(k as i32));
            }
            edges.push(1.0);
            let e = 1.0 - 1.0 / a;
            for k in 0..nb {
                let (q1, q2) = (edges[k], edges[k + 1]);
                if q2 <= q1 {
                    continue;
                }
                let m = ((1.0 - q1).powf(e) - (1.0 - q2).powf(e)) / (e * (q2 - q1));
                scen.push((1.0 + m.min(400.0), w_jump * (q2 - q1)));
            }
        } else {
            scen.push((1.0 + jump_floor, w_jump_low));
            scen.push((1.0 + jump_ceiling, w_jump_high));
        }
    }
    let market = if hp.search_spread_model > 0 {
        conditional_market::get(battery, num_steps)
    } else { None };
    let gaussian_states = if gh.is_empty() {2} else {gh.len()};
    if water_dp {
        let no_gh = [
            (1.0 - sigma, w_low),
            (1.0 + sigma, w_high),
            (1.0 + jump_floor, w_jump_low),
            (1.0 + jump_ceiling, w_jump_high),
        ];
        let scenarios = if scen.is_empty() { &no_gh[..] } else { &scen };
        return build_battery_water_dp(
            battery, der, dir_adj, da_at_node, num_steps, scenarios, market.as_deref(), gaussian_states, fleet_soc_norm, hp,
        );
    }
    let levels = hp.dp_soc_levels;
    let soc_lo = battery.soc_min_mwh;
    let span = (battery.soc_max_mwh - battery.soc_min_mwh).max(1e-9);
    let soc_step = span / (levels - 1) as f64;
    let soc_step_inv = 1.0 / soc_step;

    let mut bounds = Vec::with_capacity(levels);
    for s_idx in 0..levels {
        let soc = soc_lo + soc_step * s_idx as f64;
        let (lo, hi) = compute_action_bounds(battery, soc);
        bounds.push((lo, hi));
    }

    let mut values = vec![vec![0.0; levels]; num_steps + 1];
    let last = levels - 1;
    if !gh.is_empty() && battery.soc_min_mwh <= battery.soc_max_mwh {
        let agg = if hp.use_aggregate_reg && hp.agg_reg_lambda > 0.0 {
            Some((hp.agg_reg_lambda, fleet_soc_norm))
        } else {
            None
        };
        let st = DpStages {
            market:market.as_deref(), gaussian_states,
            battery, der, dir_adj, da_at_node, num_steps, sigma, levels, soc_lo, soc_step,
            soc_step_inv, bounds: &bounds, scen: &scen, eta_rt, friction,
            action_levels: hp.dp_action_levels, curv: hp.dp_value_curv_coef, agg,
            cache_transitions: hp.search_cache_dp_transitions,
            block_transitions: hp.search_derate_block >= 2,
        };
        let done = match (scen.len(), dir_adj.is_some(), hp.use_dp_value_shift) {
            (7, false, false) => { st.run::<7, false, false>(&mut values); true }
            (7, false, true) => { st.run::<7, false, true>(&mut values); true }
            (7, true, false) => { st.run::<7, true, false>(&mut values); true }
            (7, true, true) => { st.run::<7, true, true>(&mut values); true }
            (9, false, false) => { st.run::<9, false, false>(&mut values); true }
            (9, false, true) => { st.run::<9, false, true>(&mut values); true }
            (9, true, false) => { st.run::<9, true, false>(&mut values); true }
            (9, true, true) => { st.run::<9, true, true>(&mut values); true }
            _ => false,
        };
        if done {
            return BatteryDP {
                soc_lo,
                soc_step_inv,
                levels,
                values,
                use_shift: hp.use_dp_value_shift,
                curv_coef: hp.dp_value_curv_coef,
                ordered: Vec::new(),
            };
        }
    }
    let mut gh_best: Vec<f64> = vec![0.0; scen.len()];
    let mut gh_price: Vec<f64> = vec![0.0; scen.len()];

    for t in (0..num_steps).rev() {
        let da = da_at_node[t];
        if !gh.is_empty() {
            for (k, &(mlt, _)) in scen.iter().enumerate() {
                gh_price[k] = market.as_deref().map_or(da * mlt, |law| law.price(t,da,mlt,k>=gaussian_states));
            }
        }
        let price_low = da * (1.0 - sigma);
        let price_high = da * (1.0 + sigma);
        let price_jump_low = da * (1.0 + jump_floor);
        let price_jump_high = da * (1.0 + jump_ceiling);

        let q_low = price_low;
        let q_high = price_high;
        let charge_max = q_high * eta_rt - friction;
        let discharge_min = q_low / eta_rt + friction;

        let (left, right) = values.split_at_mut(t + 1);
        let current = &mut left[t];
        let next = &right[0];

        let actions = adaptive_action_grid(
            battery,
            charge_max,
            discharge_min,
            (price_low + price_high) * 0.5,
            hp.dp_action_levels,
        );

        for s_idx in 0..levels {
            let (lo, hi) = bounds[s_idx];
            let soc = soc_lo + soc_step * s_idx as f64;

            let mut best_low = f64::NEG_INFINITY;
            let mut best_high = f64::NEG_INFINITY;
            let mut best_jump_low = f64::NEG_INFINITY;
            let mut best_jump_high = f64::NEG_INFINITY;
            for v in gh_best.iter_mut() {
                *v = f64::NEG_INFINITY;
            }

            let dadj = dir_adj.map(|d| d[t.min(d.len() - 1)]);
            for &raw0 in &actions {
                let raw = match der {
                    Some(d) => {
                        let dd = d[t.min(d.len() - 1)];
                        if raw0 < 0.0 { raw0 * dd[0] } else { raw0 * dd[1] }
                    }
                    None => raw0,
                };
                let action = raw.clamp(lo, hi);
                let adj_rev = match dadj {
                    Some(a) => action * (if action < 0.0 { a[0] } else { a[1] }) * DELTA_T,
                    None => 0.0,
                };
                let future = {
                    let next_soc = battery.apply_action_to_soc(action, soc);
                    if hp.use_dp_value_shift {
                        interp_value_q(next, next_soc, soc_lo, soc_step_inv, last, hp.dp_value_curv_coef)
                    } else {
                        interp_value(next, next_soc, soc_lo, soc_step_inv, last)
                    }
                };

                let throughput = action.abs() * DELTA_T;
                let tx = KAPPA_TX * throughput;
                let deg = KAPPA_DEG * (throughput / battery.capacity_mwh).powi(2);

                if gh_best.is_empty() {
                best_low = best_low.max(action * price_low * DELTA_T - tx - deg + future + adj_rev);
                best_high = best_high.max(action * price_high * DELTA_T - tx - deg + future + adj_rev);
                best_jump_low =
                    best_jump_low.max(action * price_jump_low * DELTA_T - tx - deg + future + adj_rev);
                best_jump_high =
                    best_jump_high.max(action * price_jump_high * DELTA_T - tx - deg + future + adj_rev);
                }
                {
                    let nk = gh_best.len();
                    let (gb, gp) = (&mut gh_best[..nk], &gh_price[..nk]);
                    let m8 = nk - nk % 8;
                    let (gb8, gbr) = gb.split_at_mut(m8);
                    for (bc, pc) in gb8.chunks_exact_mut(8).zip(gp[..m8].chunks_exact(8)) {
                        let bc: &mut [f64; 8] = bc.try_into().unwrap();
                        let pc: &[f64; 8] = pc.try_into().unwrap();
                        for j in 0..8 {
                            let v = action * pc[j] * DELTA_T - tx - deg + future + adj_rev;
                            let b0 = bc[j];
                            bc[j] = if v > b0 { v } else { b0 };
                        }
                    }
                    let gp = &gp[m8..];
                    let m4 = gbr.len() - gbr.len() % 4;
                    let (gb4, gbr) = gbr.split_at_mut(m4);
                    for (bc, pc) in gb4.chunks_exact_mut(4).zip(gp[..m4].chunks_exact(4)) {
                        let bc: &mut [f64; 4] = bc.try_into().unwrap();
                        let pc: &[f64; 4] = pc.try_into().unwrap();
                        for j in 0..4 {
                            let v = action * pc[j] * DELTA_T - tx - deg + future + adj_rev;
                            let b0 = bc[j];
                            bc[j] = if v > b0 { v } else { b0 };
                        }
                    }
                    for (b, &pv) in gbr.iter_mut().zip(&gp[m4..]) {
                        let v = action * pv * DELTA_T - tx - deg + future + adj_rev;
                        let b0 = *b;
                        *b = if v > b0 { v } else { b0 };
                    }
                }
            }
            current[s_idx] = if gh.is_empty() {
                w_low * best_low
                    + w_high * best_high
                    + w_jump_low * best_jump_low
                    + w_jump_high * best_jump_high
            } else {
                let mut acc = 0.0_f64;
                for k in 0..scen.len() {
                    acc += scen[k].1 * gh_best[k];
                }
                acc
            };

            if hp.use_aggregate_reg && hp.agg_reg_lambda > 0.0 {
                let soc_norm = s_idx as f64 / (levels - 1) as f64;
                let diff = soc_norm - fleet_soc_norm;
                current[s_idx] -= hp.agg_reg_lambda * diff * diff;
            }
        }
    }

    BatteryDP {
        soc_lo,
        soc_step_inv,
        levels,
        values,
        use_shift: hp.use_dp_value_shift,
        curv_coef: hp.dp_value_curv_coef,
                ordered: Vec::new(),
    }
}

struct DpStages<'a> {
    market: Option<&'a conditional_market::PriceCurve>,
    gaussian_states: usize,
    battery: &'a Battery,
    der: Option<&'a [[f64; 2]]>,
    dir_adj: Option<&'a [[f64; 2]]>,
    da_at_node: &'a [f64],
    num_steps: usize,
    sigma: f64,
    levels: usize,
    soc_lo: f64,
    soc_step: f64,
    soc_step_inv: f64,
    bounds: &'a [(f64, f64)],
    scen: &'a [(f64, f64)],
    eta_rt: f64,
    friction: f64,
    action_levels: usize,
    curv: f64,
    cache_transitions: bool,
    block_transitions: bool,
    agg: Option<(f64, f64)>,
}

struct InventoryMove {
    action: f64,
    transaction_cost: f64,
    degradation: f64,
    lower: usize,
    fraction: f64,
    curvature_weight: f64,
}

struct InventoryGeometry {
    offsets: Vec<usize>,
    moves: Vec<InventoryMove>,
}

impl InventoryGeometry {
    fn build(st: &DpStages<'_>, actions: &[f64], derate: [f64; 2]) -> Self {
        let mut offsets = Vec::with_capacity(st.levels + 1);
        let mut moves = Vec::with_capacity(st.levels * actions.len());
        for (idx, &(lo, hi)) in st.bounds.iter().enumerate() {
            offsets.push(moves.len());
            let soc = st.soc_lo + st.soc_step * idx as f64;
            let mut previous = None;
            for &unscaled in actions {
                let raw = unscaled * derate[usize::from(unscaled >= 0.0)];
                let action = if raw < lo { lo } else { raw };
                let action = if action > hi { hi } else { action };
                // Clipping nearby grid actions to the same bound gives identical backups.
                if previous == Some(action.to_bits()) {
                    continue;
                }
                previous = Some(action.to_bits());
                let c = (-action).max(0.0);
                let d = action.max(0.0);
                let next = soc + st.battery.efficiency_charge * c * DELTA_T
                    - d * DELTA_T / st.battery.efficiency_discharge;
                let next = next.clamp(st.battery.soc_min_mwh, st.battery.soc_max_mwh);
                let pos = ((next - st.soc_lo) * st.soc_step_inv).clamp(0.0, (st.levels - 1) as f64);
                let lower = (pos as usize).min(st.levels - 1);
                let fraction = pos - lower as f64;
                let throughput = action.abs() * DELTA_T;
                moves.push(InventoryMove {
                    action,
                    transaction_cost: KAPPA_TX * throughput,
                    degradation: KAPPA_DEG * (throughput / st.battery.capacity_mwh).powi(2),
                    lower,
                    fraction,
                    curvature_weight: fraction * (fraction - 1.0) * st.curv,
                });
            }
        }
        offsets.push(moves.len());
        Self { offsets, moves }
    }

    fn backup<const NS: usize, const DADJ: bool, const SHIFT: bool>(
        &self, current: &mut [f64], next: &[f64], prices: &[f64; NS], weights: &[f64; NS],
        adj: [f64; 2], agg: Option<(f64, f64)>,
    ) {
        let last = next.len() - 1;
        for (idx, value) in current.iter_mut().enumerate() {
            let mut best = [f64::NEG_INFINITY; NS];
            for m in &self.moves[self.offsets[idx]..self.offsets[idx + 1]] {
                let high = (m.lower + 1).min(last);
                let linear = next[m.lower] * (1.0 - m.fraction) + next[high] * m.fraction;
                let future = if SHIFT {
                    let d2 = next[(high + 1).min(last)] - 2.0 * next[high] + next[m.lower];
                    let on = if high < last { 1.0 } else { 0.0 };
                    linear + on * (m.curvature_weight * d2)
                } else {
                    linear
                };
                let adjustment = if DADJ {
                    m.action * adj[usize::from(m.action >= 0.0)] * DELTA_T
                } else {
                    0.0
                };
                for k in 0..NS {
                    let v = m.action * prices[k] * DELTA_T - m.transaction_cost - m.degradation + future + adjustment;
                    if v > best[k] {
                        best[k] = v;
                    }
                }
            }
            let mut sum = 0.0;
            for k in 0..NS {
                sum += weights[k] * best[k];
            }
            if let Some((lambda, fleet_soc)) = agg {
                let d = idx as f64 / last as f64 - fleet_soc;
                sum -= lambda * d * d;
            }
            *value = sum;
        }
    }
}

impl<'a> DpStages<'a> {
    #[inline(never)]
    fn run<const NS: usize, const DADJ: bool, const SHIFT: bool>(&self, values: &mut [Vec<f64>]) {
        let battery = self.battery;
        let levels = self.levels;
        let last = levels - 1;
        let lastf = last as f64;
        let (soc_lo, soc_step, soc_step_inv, curv) = (self.soc_lo, self.soc_step, self.soc_step_inv, self.curv);
        let (smin, smax) = (battery.soc_min_mwh, battery.soc_max_mwh);
        let (eff_c, eff_d, cap) = (battery.efficiency_charge, battery.efficiency_discharge, battery.capacity_mwh);
        let bounds = &self.bounds[..levels];
        let mut mlt = [0.0f64; NS];
        let mut w = [0.0f64; NS];
        for k in 0..NS {
            mlt[k] = self.scen[k].0;
            w[k] = self.scen[k].1;
        }
        let mut raws: Vec<f64> = Vec::new();
        let mut geometry: [Option<InventoryGeometry>; 8] = Default::default();
        let mut active_derate = [[f64::NAN; 2]; 8];
        let first_derate = self.der.and_then(|d| d.first()).copied().unwrap_or([1.0;2]);
        for t in (0..self.num_steps).rev() {
            let da = self.da_at_node[t];
            let mut gp = [0.0f64; NS];
            for k in 0..NS {
                gp[k] = self.market.map_or(da * mlt[k], |law| law.price(t,da,mlt[k],k>=self.gaussian_states));
            }
            let price_low = da * (1.0 - self.sigma);
            let price_high = da * (1.0 + self.sigma);
            let charge_max = price_high * self.eta_rt - self.friction;
            let discharge_min = price_low / self.eta_rt + self.friction;
            let (left, right) = values.split_at_mut(t + 1);
            let current = &mut left[t][..levels];
            let next = &right[0][..levels];
            if self.cache_transitions {
                let limits = self.der.map_or([1.0; 2], |d| d[t.min(d.len()-1)]);
                if self.block_transitions || limits == [1.0; 2] || limits == first_derate {
                    let price = (price_low + price_high)*0.5;
                    let flags = usize::from(price > discharge_min) | (usize::from(price < charge_max) << 1);
                    let slot = flags + 4*usize::from(limits != [1.0;2]);
                    if self.block_transitions && limits != active_derate[slot] {
                        geometry[slot] = None;
                        active_derate[slot] = limits;
                    }
                    let g = geometry[slot].get_or_insert_with(|| {
                        let actions = adaptive_action_grid_uncached(battery,charge_max,discharge_min,price,self.action_levels);
                        InventoryGeometry::build(self,&actions,limits)
                    });
                    let adj = if DADJ {
                        let d = self.dir_adj.unwrap();
                        d[t.min(d.len()-1)]
                    } else { [0.0; 2] };
                    g.backup::<NS,DADJ,SHIFT>(current,next,&gp,&w,adj,self.agg);
                    continue;
                }
            }
            let actions = adaptive_action_grid(
                battery,
                charge_max,
                discharge_min,
                (price_low + price_high) * 0.5,
                self.action_levels,
            );
            raws.clear();
            match self.der {
                Some(d) => {
                    let dd = d[t.min(d.len() - 1)];
                    for &raw0 in &actions {
                        raws.push(if raw0 < 0.0 { raw0 * dd[0] } else { raw0 * dd[1] });
                    }
                }
                None => raws.extend_from_slice(&actions),
            }
            let a = if DADJ {
                let d = self.dir_adj.unwrap();
                d[t.min(d.len() - 1)]
            } else {
                [0.0; 2]
            };
            for s_idx in 0..levels {
                let (lo, hi) = bounds[s_idx];
                let soc = soc_lo + soc_step * s_idx as f64;
                let mut gb = [f64::NEG_INFINITY; NS];
                for &raw in raws.iter() {
                    let action = if raw < lo { lo } else { raw };
                    let action = if action > hi { hi } else { action };
                    let adj_rev = if DADJ {
                        action * (if action < 0.0 { a[0] } else { a[1] }) * DELTA_T
                    } else {
                        0.0
                    };
                    let c = (-action).max(0.0);
                    let d = action.max(0.0);
                    let new_soc = soc + eff_c * c * DELTA_T - d * DELTA_T / eff_d;
                    let new_soc = if new_soc < smin { smin } else { new_soc };
                    let next_soc = if new_soc > smax { smax } else { new_soc };
                    let p = (next_soc - soc_lo) * soc_step_inv;
                    let p = if p < 0.0 { 0.0 } else { p };
                    let pos = if p > lastf { lastf } else { p };
                    let low = (pos as usize).min(last);
                    let high = (low + 1).min(last);
                    let alpha = pos - low as f64;
                    let linear = next[low] * (1.0 - alpha) + next[high] * alpha;
                    let future = if SHIFT {
                        let h2 = (high + 1).min(last);
                        let d2v = next[h2] - 2.0 * next[high] + next[low];
                        let on = if high < last { 1.0 } else { 0.0 };
                        linear + on * (alpha * (alpha - 1.0) * curv * d2v)
                    } else {
                        linear
                    };
                    let throughput = action.abs() * DELTA_T;
                    let tx = KAPPA_TX * throughput;
                    let deg = KAPPA_DEG * (throughput / cap).powi(2);
                    for k in 0..NS {
                        let v = action * gp[k] * DELTA_T - tx - deg + future + adj_rev;
                        let b0 = gb[k];
                        gb[k] = if v > b0 { v } else { b0 };
                    }
                }
                let mut acc = 0.0_f64;
                for k in 0..NS {
                    acc += w[k] * gb[k];
                }
                current[s_idx] = acc;
                if let Some((lam, fsn)) = self.agg {
                    let soc_norm = s_idx as f64 / (levels - 1) as f64;
                    let diff = soc_norm - fsn;
                    current[s_idx] -= lam * diff * diff;
                }
            }
        }
    }
}

fn dp_action_value(
    dp: &BatteryDP,
    battery: &Battery,
    t: usize,
    soc: f64,
    price: f64,
    action: f64,
) -> f64 {
    let next_soc = battery.apply_action_to_soc(action, soc);
    immediate_profit(battery, action, price) + dp_eval_future(dp, t + 1, next_soc)
}

fn dv_dsoc(dp: &BatteryDP, t: usize, soc: f64) -> f64 {
    let next_t = (t + 1).min(dp.values.len() - 1);
    if dp.levels == 0 {
        return dp.values[next_t][1] + 2.0 * dp.values[next_t][2] * soc;
    }
    let values = &dp.values[next_t];
    let last = dp.levels - 1;
    if last == 0 {
        return 0.0;
    }
    let pos = ((soc - dp.soc_lo) * dp.soc_step_inv).clamp(0.0, last as f64);
    let mut low = pos as usize;
    if low >= last {
        low = last - 1;
    }
    (values[low + 1] - values[low]) * dp.soc_step_inv
}

fn expert_inventory_discount(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    hp: &Hyperparameters,
) -> Option<[f64; 100]> {
    let t = state.time_step;
    let future_steps = challenge.num_steps.saturating_sub(t + 1);
    if hp.search_expert_weight == 0.0 || hp.search_expert_cap == 0.0
        || future_steps == 0 || t < hp.search_expert_start
        || (hp.search_expert_end > 0 && t >= hp.search_expert_end)
        || !capstone_problem(challenge)
    {
        return None;
    }
    let da = &challenge.market.day_ahead_prices[t];
    let common = challenge.batteries.iter().map(|battery| {
        let node = battery.node;
        state.rt_prices[node] - da[node]
    }).sum::<f64>() / challenge.batteries.len() as f64;
    let fade = (future_steps as f64 / hp.search_expert_fade.max(1) as f64).min(1.0);
    let weight = hp.search_expert_weight * fade;
    let mut discounts = [0.0; 100];
    let mut active = false;
    for (b, (battery, dp)) in challenge.batteries.iter().zip(dps).enumerate() {
        let soc = state.socs[b];
        if hp.search_expert_gate & 2 != 0 {
            let span = battery.soc_max_mwh - battery.soc_min_mwh;
            let stock = (soc - battery.soc_min_mwh) / span.max(1e-9);
            if !(0.15..=0.85).contains(&stock) {
                continue;
            }
        }
        let base = dv_dsoc(dp, t, soc).max(0.0);
        let scale = da[battery.node].clamp(12.0, 150.0);
        if hp.search_expert_gate & 1 != 0 {
            let spot = state.rt_prices[battery.node];
            let buy = base * battery.efficiency_charge - KAPPA_TX;
            let sell = base / battery.efficiency_discharge + KAPPA_TX;
            let distance = (buy - spot).max(spot - sell).max(0.0);
            if distance > hp.search_expert_gate_width * scale {
                continue;
            }
        }
        let expert = super::expert_value::reservation(challenge, state, b, common);
        if expert.is_finite() {
            let cap = hp.search_expert_cap * scale;
            // The LP subtracts the discount from all pieces. A larger expert
            // reservation therefore raises the value of holding each piece
            // without flattening the original SOC curvature.
            discounts[b] = weight * (base - expert).clamp(-cap, cap);
            active |= discounts[b] != 0.0;
        }
    }
    active.then_some(discounts)
}

fn build_aggregate_dp(
    batteries: &[Battery],
    da_prices_fleet: &[f64],
    num_steps: usize,
    sigma: f64,
    p_jump: f64,
    mean_pareto: f64,
    second_pareto: f64,
    e_levels: usize,
) -> BatteryDP {
    let e_agg_min: f64 = batteries.iter().map(|b| b.soc_min_mwh).sum();
    let e_agg_max: f64 = batteries.iter().map(|b| b.soc_max_mwh).sum();
    let total_charge_mw: f64 = batteries.iter().map(|b| b.power_charge_mw).sum();
    let total_discharge_mw: f64 = batteries.iter().map(|b| b.power_discharge_mw).sum();
    let total_cap = (e_agg_max - e_agg_min).max(1.0);

    let soc_lo = e_agg_min;
    let span = (e_agg_max - e_agg_min).max(1e-9);
    let levels = e_levels.max(2);
    let soc_step = span / (levels - 1) as f64;
    let soc_step_inv = 1.0 / soc_step;
    let last = levels - 1;

    let mut agg_bounds = Vec::with_capacity(levels);
    for s_idx in 0..levels {
        let soc = soc_lo + soc_step * s_idx as f64;
        let headroom = (e_agg_max - soc).max(0.0);
        let available = (soc - e_agg_min).max(0.0);
        let max_charge = (headroom / (ETA_CHARGE * DELTA_T)).min(total_charge_mw).max(0.0);
        let max_discharge = (available * ETA_DISCHARGE / DELTA_T).min(total_discharge_mw).max(0.0);
        agg_bounds.push((-max_charge, max_discharge));
    }

    let w_jump = p_jump.clamp(0.0, 1.0);
    let w_normal = (1.0 - w_jump).max(0.0);
    let w_low = 0.5 * w_normal;
    let w_high = 0.5 * w_normal;
    let jump_floor = 1.0_f64;
    let jump_ceiling = if second_pareto.is_finite() && mean_pareto.is_finite() && mean_pareto > jump_floor + EPS {
        ((second_pareto - mean_pareto * jump_floor) / (mean_pareto - jump_floor))
            .max(mean_pareto).min(80.0)
    } else {
        mean_pareto.max(jump_floor).min(80.0)
    };
    let w_jump_high = if jump_ceiling > jump_floor + EPS {
        w_jump * ((mean_pareto - jump_floor) / (jump_ceiling - jump_floor)).clamp(0.0, 1.0)
    } else { 0.0 };
    let w_jump_low = w_jump - w_jump_high;

    let eta_rt = ETA_CHARGE * ETA_DISCHARGE;
    let friction = 2.0 * KAPPA_TX;

    let mut values = vec![vec![0.0; levels]; num_steps + 1];

    for t in (0..num_steps).rev() {
        let da = da_prices_fleet[t];
        let price_low = da * (1.0 - sigma);
        let price_high = da * (1.0 + sigma);
        let price_jump_low = da * (1.0 + jump_floor);
        let price_jump_high = da * (1.0 + jump_ceiling);

        let charge_max_low = price_low * eta_rt - friction;
        let discharge_min_low = price_low / eta_rt + friction;

        let (left, right) = values.split_at_mut(t + 1);
        let current = &mut left[t];
        let next = &right[0];

        let agg_actions = {
            let avg_price = (price_low + price_high) * 0.5;
            let in_dis = avg_price > discharge_min_low;
            let in_chg = avg_price < charge_max_low;
            let mut acts = vec![-total_charge_mw, 0.0, total_discharge_mw];
            if in_dis {
                for i in 1..5usize { acts.push(i as f64 / 5.0 * total_discharge_mw); }
            }
            if in_chg {
                for i in 1..5usize { acts.push(-(i as f64 / 5.0 * total_charge_mw)); }
            }
            acts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            acts.dedup_by(|a, b| (*a - *b).abs() < EPS);
            acts
        };

        for s_idx in 0..levels {
            let (lo, hi) = agg_bounds[s_idx];
            let soc = soc_lo + soc_step * s_idx as f64;

            let apply = |action: f64| -> f64 {
                if action < 0.0 {
                    soc + (-action) * ETA_CHARGE * DELTA_T
                } else if action > 0.0 {
                    soc - action * DELTA_T / ETA_DISCHARGE
                } else {
                    soc
                }
            };

            let imm_profit = |action: f64, price: f64| -> f64 {
                let throughput = action.abs() * DELTA_T;
                action * price * DELTA_T
                    - KAPPA_TX * throughput
                    - KAPPA_DEG * (throughput / total_cap).powi(2)
            };

            let mut best_low = f64::NEG_INFINITY;
            let mut best_high = f64::NEG_INFINITY;
            let mut best_jlo = f64::NEG_INFINITY;
            let mut best_jhi = f64::NEG_INFINITY;

            for &raw in &agg_actions {
                let action = raw.clamp(lo, hi);
                let ns = apply(action).clamp(soc_lo, e_agg_max);
                let future = interp_value(next, ns, soc_lo, soc_step_inv, last);
                best_low = best_low.max(imm_profit(action, price_low) + future);
                best_high = best_high.max(imm_profit(action, price_high) + future);
                best_jlo = best_jlo.max(imm_profit(action, price_jump_low) + future);
                best_jhi = best_jhi.max(imm_profit(action, price_jump_high) + future);
            }
            current[s_idx] = w_low * best_low + w_high * best_high
                + w_jump_low * best_jlo + w_jump_high * best_jhi;
        }
    }

    BatteryDP { soc_lo, soc_step_inv, levels, values, use_shift: false, curv_coef: 0.5, ordered: Vec::new() }
}

#[inline(always)]
fn aggregate_dv_dsoc(agg_dp: &BatteryDP, t: usize, e_agg: f64) -> f64 {
    dv_dsoc(agg_dp, t, e_agg)
}

fn pick_dp_action(
    dp: &BatteryDP,
    battery: &Battery,
    t: usize,
    soc: f64,
    price: f64,
    bounds: (f64, f64),
    hp: &Hyperparameters,
) -> f64 {
    let (lo, hi) = bounds;

    if dp.levels == 0 {
        let next_t = (t + 1).min(dp.values.len() - 1);
        let beta_f = dp.values[next_t][1];
        let gamma_f = dp.values[next_t][2];
        let dt = DELTA_T;
        let cap2 = (battery.capacity_mwh * battery.capacity_mwh).max(1e-9);
        let c2 = dt * dt * (gamma_f / (ETA_DISCHARGE * ETA_DISCHARGE) - KAPPA_DEG / cap2);
        let c1 = dt * (price - KAPPA_TX - (beta_f + 2.0 * gamma_f * soc) / ETA_DISCHARGE);
        let a_d = if c2 < -1e-12 {
            (-c1 / (2.0 * c2)).clamp(0.0_f64.max(lo), hi)
        } else {
            if c1 > 0.0 { hi } else { 0.0_f64.max(lo) }
        };
        let d2 = dt * dt * (gamma_f * ETA_CHARGE * ETA_CHARGE - KAPPA_DEG / cap2);
        let d1 = dt * (price + KAPPA_TX - ETA_CHARGE * (beta_f + 2.0 * gamma_f * soc));
        let a_c = if d2 < -1e-12 {
            (-d1 / (2.0 * d2)).clamp(lo, 0.0_f64.min(hi))
        } else {
            if d1 < 0.0 { lo } else { 0.0_f64.min(hi) }
        };
        let mut best_action = 0.0_f64.clamp(lo, hi);
        let mut best_value = dp_action_value(dp, battery, t, soc, price, best_action);
        for &a in &[a_d, a_c, lo, hi] {
            let ac = a.clamp(lo, hi);
            let val = dp_action_value(dp, battery, t, soc, price, ac);
            if val > best_value { best_value = val; best_action = ac; }
        }
        return best_action;
    }

    if lo <= hi && battery.soc_min_mwh <= battery.soc_max_mwh {
        let eta_rt = ETA_CHARGE * ETA_DISCHARGE;
        let friction = 2.0 * KAPPA_TX;
        let grid = adaptive_action_grid(
            battery, price * eta_rt - friction, price / eta_rt + friction, price, hp.policy_action_levels,
        );
        return if dp.use_shift {
            pick_dp_action_fast::<true>(dp, battery, t, soc, price, lo, hi, &grid)
        } else {
            pick_dp_action_fast::<false>(dp, battery, t, soc, price, lo, hi, &grid)
        };
    }

    let mut best_action = 0.0_f64.clamp(lo, hi);
    let mut best_value = dp_action_value(dp, battery, t, soc, price, best_action);

    let eta_rt = ETA_CHARGE * ETA_DISCHARGE;
    let friction = 2.0 * KAPPA_TX;
    let charge_max = price * eta_rt - friction;
    let discharge_min = price / eta_rt + friction;

    for raw in adaptive_action_grid(battery, charge_max, discharge_min, price, hp.policy_action_levels) {
        let action = raw.clamp(lo, hi);
        let value = dp_action_value(dp, battery, t, soc, price, action);
        if value > best_value {
            best_value = value;
            best_action = action;
        }
    }
    for action in [lo, hi] {
        let value = dp_action_value(dp, battery, t, soc, price, action);
        if value > best_value {
            best_value = value;
            best_action = action;
        }
    }

    best_action
}

#[inline(never)]
fn pick_dp_action_fast<const SHIFT: bool>(
    dp: &BatteryDP,
    battery: &Battery,
    t: usize,
    soc: f64,
    price: f64,
    lo: f64,
    hi: f64,
    grid: &[f64],
) -> f64 {
    let _phase = sp69_guard(13);
    sp69_note(1, 1);
    let tn = (t + 1).min(dp.values.len() - 1);
    let last = dp.levels - 1;
    let lastf = last as f64;
    let values = &dp.values[tn][..=last];
    let (soc_lo, step_inv, curv) = (dp.soc_lo, dp.soc_step_inv, dp.curv_coef);
    let (smin, smax) = (battery.soc_min_mwh, battery.soc_max_mwh);
    let (eff_c, eff_d, cap) = (battery.efficiency_charge, battery.efficiency_discharge, battery.capacity_mwh);
    let value_of = |action: f64| -> f64 {
        sp69_note(2, 1);
        let throughput = action.abs() * DELTA_T;
        let ip = action * price * DELTA_T
            - KAPPA_TX * throughput
            - KAPPA_DEG * (throughput / cap).powi(2);
        let c = (-action).max(0.0);
        let d = action.max(0.0);
        let new_soc = soc + eff_c * c * DELTA_T - d * DELTA_T / eff_d;
        let new_soc = if new_soc < smin { smin } else { new_soc };
        let next_soc = if new_soc > smax { smax } else { new_soc };
        let p = (next_soc - soc_lo) * step_inv;
        let p = if p < 0.0 { 0.0 } else { p };
        let pos = if p > lastf { lastf } else { p };
        let low = (pos as usize).min(last);
        let high = (low + 1).min(last);
        let alpha = pos - low as f64;
        let linear = values[low] * (1.0 - alpha) + values[high] * alpha;
        let future = if SHIFT {
            let h2 = (high + 1).min(last);
            let d2v = values[h2] - 2.0 * values[high] + values[low];
            let on = if high < last { 1.0 } else { 0.0 };
            linear + on * (alpha * (alpha - 1.0) * curv * d2v)
        } else {
            linear
        };
        ip + future
    };
    let a0 = if 0.0 < lo { lo } else { 0.0 };
    let mut best_action = if a0 > hi { hi } else { a0 };
    let mut best_value = value_of(best_action);
    if !SHIFT && grid.len() >= 12 && lo <= 0.0 && hi >= 0.0 {
        if let Some(&[size, defect]) = dp.ordered.get(tn) {
            let max_action = (-lo).max(hi);
            let max_cash = DELTA_T*max_action*(price.abs()+KAPPA_TX)
                + KAPPA_DEG*(DELTA_T*max_action/cap).powi(2);
            let soc_condition = (1.0 + soc.abs() + smin.abs() + smax.abs()) * step_inv;
            let error = 256.0*f64::EPSILON*(1.0 + size*(1.0 + soc_condition) + max_cash);
            // The first and last grid entries bracket the physical intervals
            // in adaptive_action_grid. Preserve the original insertion order
            // of clamped endpoints and the incumbent zero action.
            if error.is_finite() && defect.is_finite()
                && grid[0] <= lo && grid[grid.len()-1] >= hi
                && soc >= smin && soc <= smax
            {
                let begin = grid.partition_point(|x| *x <= lo);
                let end = grid.partition_point(|x| *x < hi);
                if lo == hi { return best_action; }
                if begin <= end {
                    let middle = begin + grid[begin..end].partition_point(|x| *x < 0.0);
                    let mut consider = |x| {
                        let score = value_of(x);
                        if score > best_value {
                            best_action = x;
                            best_value = score;
                        }
                    };
                    consider(lo);
                    let pos = (soc-soc_lo)*step_inv;
                    let (charge, discharge) = (-lo*eff_c*DELTA_T, hi*DELTA_T/eff_d);
                    let buy = ordered_actions::slope_bounds(
                        values, defect, step_inv, pos, pos+charge*step_inv,
                    );
                    let sell = ordered_actions::slope_bounds(
                        values, defect, step_inv, pos-discharge*step_inv, pos,
                    );
                    let deg = 2.0*KAPPA_DEG*DELTA_T/(cap*cap);
                    let noise = error * step_inv * DELTA_T;
                    ordered_actions::scan(
                        &grid[begin..middle], &value_of, &mut consider,
                        error, defect*step_inv*eff_c*DELTA_T,
                        [DELTA_T*(price+KAPPA_TX-eff_c*buy[1])-noise,
                         DELTA_T*(price+KAPPA_TX-eff_c*buy[0]-deg*lo)+noise],
                    );
                    ordered_actions::scan(
                        &grid[middle..end], &value_of, &mut consider,
                        error, defect*step_inv*DELTA_T/eff_d,
                        [DELTA_T*(price-KAPPA_TX-sell[1]/eff_d-deg*hi)-noise,
                         DELTA_T*(price-KAPPA_TX-sell[0]/eff_d)+noise],
                    );
                    consider(hi);
                    return best_action;
                }
            }
        }
    }
    for &raw in grid.iter() {
        let action = if raw < lo { lo } else { raw };
        let action = if action > hi { hi } else { action };
        let value = value_of(action);
        let take = value > best_value;
        best_value = if take { value } else { best_value };
        best_action = if take { action } else { best_action };
    }
    for action in [lo, hi] {
        let value = value_of(action);
        let take = value > best_value;
        best_value = if take { value } else { best_value };
        best_action = if take { action } else { best_action };
    }
    best_action
}

fn pilot_knot_action(
    dp: &BatteryDP,
    battery: &Battery,
    t: usize,
    soc: f64,
    price: f64,
    bounds: (f64, f64),
    hp: &Hyperparameters,
) -> f64 {
    let (lo, hi) = bounds;
    if dp.levels < 2 || lo > 0.0 || hi < 0.0 || dp.soc_step_inv <= 0.0 {
        return pick_dp_action(dp, battery, t, soc, price, bounds, hp);
    }
    let discrete = hp.search_pilot_knots == 1;
    let grid = if discrete {
        let efficiency = ETA_CHARGE * ETA_DISCHARGE;
        let friction = 2.0 * KAPPA_TX;
        adaptive_action_grid(
            battery, price * efficiency - friction, price / efficiency + friction,
            price, hp.policy_action_levels,
        )
    } else {
        Vec::new()
    };
    let mut best_action = 0.0;
    let mut best_value = dp_action_value(dp, battery, t, soc, price, best_action);
    let mut best_rank = 0usize;
    let mut consider = |action, rank| {
        let value = dp_action_value(dp, battery, t, soc, price, action);
        if value > best_value || (value == best_value && rank < best_rank) {
            best_value = value;
            best_action = action;
            best_rank = rank;
        }
    };
    let mut offer = |action: f64| {
        if discrete {
            let upper = grid.partition_point(|&sample| sample < action);
            let first = upper.saturating_sub(1);
            for rank in first..(upper + 1).min(grid.len()) {
                consider(grid[rank].clamp(lo, hi), rank + 1);
            }
        } else {
            consider(action.clamp(lo, hi), 1);
        }
    };
    let last = dp.levels - 1;
    let values = &dp.values[(t + 1).min(dp.values.len() - 1)];
    let position = (soc - dp.soc_lo) * dp.soc_step_inv;
    let degradation = KAPPA_DEG * (DELTA_T / battery.capacity_mwh).powi(2);
    for (start, end, mwh_per_mw, energy_price) in [
        (lo, 0.0, -battery.efficiency_charge * DELTA_T, price + KAPPA_TX),
        (0.0, hi, -DELTA_T / battery.efficiency_discharge, price - KAPPA_TX),
    ] {
        if end <= start {
            continue;
        }
        let rate = mwh_per_mw * dp.soc_step_inv;
        let low = ((position + rate * end).max(0.0) as usize).min(last - 1);
        let high = ((position + rate * start).max(0.0) as usize).min(last - 1);
        offer(start);
        offer(end);
        for cell in low..=high {
            let a = start.max((cell as f64 + 1.0 - position) / rate);
            let b = end.min((cell as f64 - position) / rate);
            if a > b {
                continue;
            }
            offer(a);
            offer(b);
            // Within an SOC cell, the existing interpolator and degradation
            // together are quadratic. Only its concave peak or the endpoints
            // can win. The exact-grid arm offers the neighbours of each point.
            let bend = if dp.use_shift && cell + 1 < last {
                dp.curv_coef * (values[cell + 2] - 2.0 * values[cell + 1] + values[cell])
            } else {
                0.0
            };
            let curvature = bend * rate * rate - degradation;
            if curvature < 0.0 {
                let offset = position - cell as f64;
                let linear = energy_price * DELTA_T
                    + rate * (values[cell + 1] - values[cell] + bend * (2.0 * offset - 1.0));
                let peak = -linear / (2.0 * curvature);
                if peak > a && peak < b {
                    offer(peak);
                }
            }
        }
    }
    best_action
}

fn admm_dispatch(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    init_actions: &[f64],
    hp: &Hyperparameters,
) -> Vec<f64> {
    let n_b = challenge.num_batteries;
    let n_l = sens.len();
    let rho = hp.admm_rho;
    const TOL: f64 = 0.05;

    let mut any_violated = false;
    for l in 0..n_l {
        let limit = challenge.network.flow_limits[l];
        let mut f = base_flows[l];
        for b in 0..n_b { f += sens[l][b] * init_actions[b]; }
        if f.abs() > limit + EPS_FLOW { any_violated = true; break; }
    }
    if !any_violated { return init_actions.to_vec(); }

    let mut actions = init_actions.to_vec();

    let zero = vec![0.0_f64; n_b];
    let mut best_feasible = zero.clone();
    let mut best_feasible_val = total_step_value(challenge, state, dps, &zero);

    let mut s: Vec<f64> = (0..n_l).map(|l| {
        let limit = challenge.network.flow_limits[l];
        let mut bat_f = 0.0_f64;
        for b in 0..n_b { bat_f += sens[l][b] * actions[b]; }
        (base_flows[l] + bat_f).clamp(-limit, limit)
    }).collect();

    let mut y = vec![0.0_f64; n_l];

    for _iter in 0..hp.max_admm_iters {
        let prev_actions = actions.clone();

        let mut bat_flow = vec![0.0_f64; n_l];
        for l in 0..n_l {
            for b in 0..n_b { bat_flow[l] += sens[l][b] * actions[b]; }
        }

        const GRID: usize = 65;
        for b in 0..n_b {
            let battery = &challenge.batteries[b];
            let soc = state.socs[b];
            let price = state.rt_prices[battery.node];
            let (lo, hi) = state.action_bounds[b];

            let offsets: Vec<(f64, f64)> = (0..n_l).filter_map(|l| {
                let imp = sens[l][b];
                if imp.abs() < 1e-12 { return None; }
                let off = s[l] - base_flows[l] + y[l] / rho
                    - (bat_flow[l] - imp * actions[b]);
                Some((off, imp))
            }).collect();

            let step = if hi > lo { (hi - lo) / GRID as f64 } else { 0.0 };
            let mut best_u = actions[b];
            let mut best_val = f64::NEG_INFINITY;

            for k in 0..=GRID {
                let u = (lo + k as f64 * step).clamp(lo, hi);
                let next_soc = battery.apply_action_to_soc(u, soc);
                let future = dp_eval_future(&dps[b], state.time_step + 1, next_soc);
                let profit = immediate_profit(battery, u, price) + future;
                let penalty: f64 = offsets.iter().map(|&(off, imp)| {
                    let err = off - imp * u;
                    (rho / 2.0) * err * err
                }).sum();
                let val = profit - penalty;
                if val > best_val { best_val = val; best_u = u; }
            }

            let delta = best_u - actions[b];
            for l in 0..n_l { bat_flow[l] += sens[l][b] * delta; }
            actions[b] = best_u;
        }

        for l in 0..n_l {
            let limit = challenge.network.flow_limits[l];
            s[l] = (bat_flow[l] + base_flows[l] - y[l] / rho).clamp(-limit, limit);
        }

        let mut max_resid = 0.0_f64;
        for l in 0..n_l {
            let resid = s[l] - bat_flow[l] - base_flows[l];
            y[l] += rho * resid;
            max_resid = max_resid.max(resid.abs());
        }
        let max_du = (0..n_b)
            .map(|b| (actions[b] - prev_actions[b]).abs())
            .fold(0.0_f64, f64::max);

        if is_flow_feasible(challenge, state, &actions) {
            let val = total_step_value(challenge, state, dps, &actions);
            if val > best_feasible_val {
                best_feasible_val = val;
                best_feasible = actions.clone();
            }
        }

        if max_resid < TOL && max_du < TOL { break; }
    }

    best_feasible
}

fn build_sensitivity(challenge: &Challenge) -> Vec<Vec<f64>> {
    let m = challenge.num_batteries;
    let n_lines = challenge.network.num_lines;
    let slack = challenge.network.slack_bus;
    let mut sens = vec![vec![0.0; m]; n_lines];
    for l in 0..n_lines {
        let ptdf_slack = challenge.network.ptdf[l][slack];
        for b in 0..m {
            let node = challenge.batteries[b].node;
            sens[l][b] = challenge.network.ptdf[l][node] - ptdf_slack;
        }
    }
    sens
}

fn build_gram(sens: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = sens.len();
    let mut gram = vec![vec![0.0_f64; n]; n];
    for l in 0..n {
        for k in l..n {
            let dot: f64 = sens[l].iter().zip(sens[k].iter()).map(|(a, b)| a * b).sum();
            gram[l][k] = dot;
            gram[k][l] = dot;
        }
    }
    gram
}

fn ct_simulate_flows(
    challenge: &Challenge,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    candidate_lines: &[usize],
    hp: &Hyperparameters,
    pt: Option<&[Vec<f64>]>,
    flow_cache: Option<&Mutex<ExogenousFlowCache>>,
) -> Vec<Vec<f64>> {
    let n_b = challenge.num_batteries;
    let n_t = challenge.num_steps;
    let n_l = sens.len();
    let mut socs: Vec<f64> = challenge.batteries.iter().map(|b| b.soc_initial_mwh).collect();
    let mut flows_all = Vec::with_capacity(n_t);
    for t in 0..n_t {
        let mut action = vec![0.0_f64; n_b];
        for b in 0..n_b {
            let battery = &challenge.batteries[b];
            let soc = socs[b];
            let (lo, hi) = compute_action_bounds(battery, soc);
            if hi - lo > EPS {
                let price = plan_price(challenge, pt, t, battery.node);
                action[b] = pick_dp_action(&dps[b], battery, t, soc, price, (lo, hi), hp);
            }
        }
        let exo = cached_exogenous_flows(
            challenge, t, &challenge.exogenous_injections[t], flow_cache,
        );
        let mut flows_t = vec![0.0_f64; n_l];
        for &l in candidate_lines {
            flows_t[l] = exo[l] + sens[l].iter().zip(action.iter()).map(|(s, a)| s * a).sum::<f64>();
        }
        flows_all.push(flows_t);
        for b in 0..n_b {
            let battery = &challenge.batteries[b];
            socs[b] = battery.apply_action_to_soc(action[b], socs[b])
                .clamp(battery.soc_min_mwh, battery.soc_max_mwh);
        }
    }
    flows_all
}

#[inline]
fn line_flow(sens_row: &[f64], action: &[f64], base: f64) -> f64 {
    let mut f = base;
    for b in 0..action.len() {
        f += sens_row[b] * action[b];
    }
    f
}

fn project_polytope(
    action: &mut [f64],
    bounds: &[(f64, f64)],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    limits: &[f64],
    max_iters: usize,
    gram: Option<&[Vec<f64>]>,
    relax: f64,
) -> bool {
    let n_lines = sens.len();

    if let Some(gram) = gram {
        let mut flows: Vec<f64> = (0..n_lines)
            .map(|l| line_flow(&sens[l], action, base_flows[l]))
            .collect();

        const RESYNC_PERIOD: usize = 16;

        for iter in 0..max_iters {
            if iter > 0 && iter % RESYNC_PERIOD == 0 {
                for l in 0..n_lines {
                    flows[l] = line_flow(&sens[l], action, base_flows[l]);
                }
            }

            for (b, (a, &(lo, hi))) in action.iter_mut().zip(bounds.iter()).enumerate() {
                let old = *a;
                if *a < lo { *a = lo; }
                if *a > hi { *a = hi; }
                let delta = *a - old;
                if delta != 0.0 {
                    for l in 0..n_lines {
                        flows[l] += sens[l][b] * delta;
                    }
                }
            }

            let mut worst_l: usize = usize::MAX;
            let mut worst_excess: f64 = 0.0;
            let mut worst_sign: f64 = 0.0;
            let mut worst_limit: f64 = 1.0;
            for l in 0..n_lines {
                let f = flows[l];
                let limit = limits[l];
                let excess = f.abs() - limit;
                if excess > worst_excess {
                    worst_excess = excess;
                    worst_l = l;
                    worst_sign = if f >= 0.0 { 1.0 } else { -1.0 };
                    worst_limit = limit;
                }
            }
            if worst_l == usize::MAX || worst_excess <= EPS_FLOW * worst_limit.max(1.0) {
                return flows_within_limits(&flows, limits);
            }

            let norm_sq = gram[worst_l][worst_l];
            if norm_sq < 1e-14 {
                return false;
            }
            let mu = worst_excess / norm_sq;
            let row = &sens[worst_l];
            for b in 0..action.len() {
                action[b] -= worst_sign * mu * row[b];
            }
            let gram_row = &gram[worst_l];
            let coeff = worst_sign * mu;
            for l in 0..n_lines {
                flows[l] -= coeff * gram_row[l];
            }
        }

        for (a, &(lo, hi)) in action.iter_mut().zip(bounds.iter()) {
            if *a < lo { *a = lo; }
            if *a > hi { *a = hi; }
        }
        for l in 0..n_lines {
            let f = line_flow(&sens[l], action, base_flows[l]);
            if f.abs() - limits[l] > EPS_FLOW * limits[l] {
                return false;
            }
        }
        true
    } else {
        for _ in 0..max_iters {
            for (a, &(lo, hi)) in action.iter_mut().zip(bounds.iter()) {
                if *a < lo { *a = lo; }
                if *a > hi { *a = hi; }
            }
            let mut worst_l: usize = usize::MAX;
            let mut worst_excess: f64 = 0.0;
            let mut worst_sign: f64 = 0.0;
            let mut worst_limit: f64 = 1.0;
            for l in 0..n_lines {
                let f = line_flow(&sens[l], action, base_flows[l]);
                let limit = limits[l];
                let excess = f.abs() - limit;
                if excess > worst_excess {
                    worst_excess = excess;
                    worst_l = l;
                    worst_sign = if f >= 0.0 { 1.0 } else { -1.0 };
                    worst_limit = limit;
                }
            }
            if worst_l == usize::MAX || worst_excess <= EPS_FLOW * worst_limit.max(1.0) {
                for l in 0..n_lines {
                    let f = line_flow(&sens[l], action, base_flows[l]);
                    if f.abs() - limits[l] > EPS_FLOW * limits[l] {
                        return false;
                    }
                }
                return true;
            }
            let row = &sens[worst_l];
            let norm_sq: f64 = row.iter().map(|x| x * x).sum();
            if norm_sq < 1e-14 {
                return false;
            }
            let mu = if relax == 1.0 {
                worst_excess / norm_sq
            } else {
                relax * worst_excess / norm_sq
            };
            for b in 0..action.len() {
                action[b] -= worst_sign * mu * row[b];
            }
        }
        for (a, &(lo, hi)) in action.iter_mut().zip(bounds.iter()) {
            if *a < lo { *a = lo; }
            if *a > hi { *a = hi; }
        }
        for l in 0..n_lines {
            let f = line_flow(&sens[l], action, base_flows[l]);
            if f.abs() - limits[l] > EPS_FLOW * limits[l] {
                return false;
            }
        }
        true
    }
}

fn safe_project_to_feasible(
    challenge: &Challenge,
    state: &State,
    action: &mut Vec<f64>,
    sens: &[Vec<f64>],
    base_flows: &[f64],
    hp: &Hyperparameters,
    gram: Option<&[Vec<f64>]>,
) {
    let limits = &challenge.network.flow_limits;
    let ok = project_polytope(action, &state.action_bounds, sens, base_flows, limits, hp.proj_max_iters, gram, hp.proj_relax);
    if ok {
        return;
    }
    let original = action.clone();
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..hp.bisect_iters {
        let mid = 0.5 * (lo + hi);
        for b in 0..action.len() {
            action[b] = original[b] * mid;
        }
        clamp_to_bounds(action, &state.action_bounds);
        if is_flow_feasible(challenge, state, action) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    for b in 0..action.len() {
        action[b] = original[b] * lo;
    }
    clamp_to_bounds(action, &state.action_bounds);
    if !is_flow_feasible(challenge, state, action) {
        for a in action.iter_mut() { *a = 0.0; }
    }
}

fn total_step_value(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    action: &[f64],
) -> f64 {
    let mut total = 0.0;
    for b in 0..challenge.num_batteries {
        let battery = &challenge.batteries[b];
        total += dp_action_value(
            &dps[b],
            battery,
            state.time_step,
            state.socs[b],
            state.rt_prices[battery.node],
            action[b],
        );
    }
    total
}

fn analytic_gradient(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    action: &[f64],
    delta_cong: &[Vec<f64>],
    cwv_lambda: f64,
) -> Vec<f64> {
    let t = state.time_step;
    let mut grad = vec![0.0_f64; action.len()];
    for b in 0..action.len() {

        let dc = delta_cong.get(b).and_then(|v| v.get(t)).copied().unwrap_or(0.0);
        let battery = &challenge.batteries[b];
        let price = state.rt_prices[battery.node];
        let u = action[b];
        let s = if u > EPS { 1.0 } else if u < -EPS { -1.0 } else { 0.0 };
        let cap2 = battery.capacity_mwh.powi(2).max(1e-9);
        let imm = price * DELTA_T
            - s * KAPPA_TX * DELTA_T
            - 2.0 * KAPPA_DEG * DELTA_T * DELTA_T * u / cap2;

        let next_soc = battery.apply_action_to_soc(u, state.socs[b]);
        let dsoc_du = if u > 0.0 {
            if next_soc <= battery.soc_min_mwh + EPS { 0.0 } else { -DELTA_T / ETA_DISCHARGE }
        } else if u < 0.0 {
            if next_soc >= battery.soc_max_mwh - EPS { 0.0 } else { -ETA_CHARGE * DELTA_T }
        } else {
            -0.5 * (DELTA_T / ETA_DISCHARGE + ETA_CHARGE * DELTA_T)
        };
        let dv = dv_dsoc(&dps[b], state.time_step, next_soc) + cwv_lambda * dc;
        grad[b] = imm + dv * dsoc_du;
    }
    grad
}

fn joint_triplet_polish(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    actions: &mut Vec<f64>,
    hp: &Hyperparameters,
) {
    let num_b = challenge.num_batteries;
    let num_l = challenge.network.flow_limits.len();
    if num_b < 3 {
        return;
    }
    let t = state.time_step;
    let limits = &challenge.network.flow_limits;
    let mut flows = vec![0.0_f64; num_l];
    for l in 0..num_l {
        let mut f = base_flows[l];
        for b in 0..num_b {
            f += sens[l][b] * actions[b];
        }
        flows[l] = f;
    }

    let top_k = hp.joint_triplet_top_k.max(3).min(num_b);
    let mut batt_scores: Vec<(f64, usize)> = (0..num_b).map(|b| (actions[b].abs(), b)).collect();
    batt_scores.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let active: Vec<usize> = batt_scores.iter().take(top_k).map(|&(_, b)| b).collect();

    let triplet_budget = hp.joint_triplet_budget.max(1);
    let mut tested = 0usize;
    'outer: for ii in 0..top_k {
        let i = active[ii];
        let batt_i = &challenge.batteries[i];
        let price_i = state.rt_prices[batt_i.node];
        let soc_i = state.socs[i];
        let (lo_i, hi_i) = state.action_bounds[i];
        let span_i = hi_i - lo_i;
        for jj in (ii + 1)..top_k {
            let j = active[jj];
            let batt_j = &challenge.batteries[j];
            let price_j = state.rt_prices[batt_j.node];
            let soc_j = state.socs[j];
            let (lo_j, hi_j) = state.action_bounds[j];
            let span_j = hi_j - lo_j;
            for kk in (jj + 1)..top_k {
                let k = active[kk];
                if tested >= triplet_budget {
                    break 'outer;
                }
                tested += 1;
                let batt_k = &challenge.batteries[k];
                let price_k = state.rt_prices[batt_k.node];
                let soc_k = state.socs[k];
                let (lo_k, hi_k) = state.action_bounds[k];
                let span_k = hi_k - lo_k;
                let cur_i = actions[i];
                let cur_j = actions[j];
                let cur_k = actions[k];
                let base_val = dp_action_value(&dps[i], batt_i, t, soc_i, price_i, cur_i)
                    + dp_action_value(&dps[j], batt_j, t, soc_j, price_j, cur_j)
                    + dp_action_value(&dps[k], batt_k, t, soc_k, price_k, cur_k);
                let mut best_val = base_val;
                let mut best_i = cur_i;
                let mut best_j = cur_j;
                let mut best_k = cur_k;
                for &alpha_ij in &[-0.5_f64, -0.25, 0.25, 0.5] {
                    let cand_i = (cur_i + alpha_ij * span_i).clamp(lo_i, hi_i);
                    let cand_j = (cur_j - alpha_ij * span_j).clamp(lo_j, hi_j);
                    let delta_i = cand_i - cur_i;
                    let delta_j = cand_j - cur_j;
                    for &alpha_k in &[-0.25_f64, 0.0, 0.25] {
                        let cand_k = (cur_k + alpha_k * span_k).clamp(lo_k, hi_k);
                        let delta_k = cand_k - cur_k;
                        let mut feasible = true;
                        for l in 0..num_l {
                            let limit = limits[l];
                            if limit <= 1e-6 {
                                continue;
                            }
                            let f_new = flows[l]
                                + sens[l][i] * delta_i
                                + sens[l][j] * delta_j
                                + sens[l][k] * delta_k;
                            if f_new.abs() > limit {
                                feasible = false;
                                break;
                            }
                        }
                        if !feasible {
                            continue;
                        }
                        let val = dp_action_value(&dps[i], batt_i, t, soc_i, price_i, cand_i)
                            + dp_action_value(&dps[j], batt_j, t, soc_j, price_j, cand_j)
                            + dp_action_value(&dps[k], batt_k, t, soc_k, price_k, cand_k);
                        if val > best_val + 1e-9 {
                            best_val = val;
                            best_i = cand_i;
                            best_j = cand_j;
                            best_k = cand_k;
                        }
                    }
                }
                if (best_i - cur_i).abs() > EPS
                    || (best_j - cur_j).abs() > EPS
                    || (best_k - cur_k).abs() > EPS
                {
                    let delta_i = best_i - cur_i;
                    let delta_j = best_j - cur_j;
                    let delta_k = best_k - cur_k;
                    actions[i] = best_i;
                    actions[j] = best_j;
                    actions[k] = best_k;
                    for l in 0..num_l {
                        flows[l] +=
                            sens[l][i] * delta_i + sens[l][j] * delta_j + sens[l][k] * delta_k;
                    }
                }
            }
        }
    }
}

fn projected_gradient_ascent(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    seed: Vec<f64>,
    hp: &Hyperparameters,
    delta_cong: &[Vec<f64>],
    cwv_lambda: f64,
    gram: Option<&[Vec<f64>]>,
    budget_pct: usize,
    prune_floor: f64,
) -> (Vec<f64>, f64) {
    let mut action = seed;
    safe_project_to_feasible(challenge, state, &mut action, sens, base_flows, hp, gram);
    let mut best_value = total_step_value(challenge, state, dps, &action);
    let mut best_action = action.clone();

    let max_power: f64 = challenge
        .batteries
        .iter()
        .map(|b| b.power_charge_mw.max(b.power_discharge_mw))
        .fold(1.0_f64, f64::max);

    let mut lr = max_power * 0.5;
    let mut velocity = vec![0.0_f64; action.len()];

    let base_budget = (hp.grad_outer_iters * budget_pct / 100).max(1);
    let claim_cap = (hp.grad_outer_iters as i64) * (hp.pga_pool_claim_pct as i64) / 100;
    let extra = iter_pool_claim(claim_cap) as usize;
    let total_limit = base_budget + extra;

    let precond: Option<Vec<f64>> = if hp.use_pga_precond {
        let n_b = action.len();
        let mut w: Vec<f64> = challenge
            .batteries
            .iter()
            .take(n_b)
            .map(|b| b.capacity_mwh.powi(2).max(1e-9))
            .collect();
        let mean = w.iter().sum::<f64>() / (n_b.max(1) as f64);
        if mean > 0.0 {
            let c = hp.pga_precond_clamp.max(1.0);
            for x in w.iter_mut() {
                *x = (*x / mean).clamp(1.0 / c, c);
            }
            Some(w)
        } else {
            None
        }
    } else {
        None
    };

    let nm_memory = hp.pga_nm_memory;
    let mut nm_ring: Vec<f64> = Vec::with_capacity(nm_memory);

    let prune_active = hp.pga_dom_prune_pct > 0 && prune_floor.is_finite();
    let prune_slack = hp.pga_dom_prune_pct as f64 / 100.0;
    let mut last_gain = f64::INFINITY;
    let mut pruned = false;

    let mut iters_run = 0usize;
    let mut exited_early = false;
    for outer_iter in 0..total_limit {
        iters_run += 1;
        let grad = analytic_gradient(challenge, state, dps, &action, delta_cong, cwv_lambda);
        let g_norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if g_norm < 1e-9 {
            exited_early = true;
            break;
        }

        let beta_t = if hp.use_cosine_beta && base_budget > 1 {
            let frac = outer_iter as f64 / (base_budget - 1) as f64;
            BETA_END + (MOMENTUM_BETA - BETA_END) * (1.0 + (std::f64::consts::PI * frac).cos()) * 0.5
        } else {
            MOMENTUM_BETA
        };

        let dir: Vec<f64> = if hp.use_momentum {
            grad.iter()
                .zip(velocity.iter())
                .map(|(g, v)| beta_t * v + g)
                .collect()
        } else {
            grad.clone()
        };

        let step_dir: Vec<f64> = match precond.as_ref() {
            Some(w) => {
                let mut p: Vec<f64> = dir.iter().zip(w.iter()).map(|(d, wi)| d * wi).collect();
                let d_norm: f64 = dir.iter().map(|d| d * d).sum::<f64>().sqrt();
                let p_norm: f64 = p.iter().map(|x| x * x).sum::<f64>().sqrt();
                if p_norm > 1e-300 {
                    let renorm = d_norm / p_norm;
                    for x in p.iter_mut() {
                        *x *= renorm;
                    }
                }
                p
            }
            None => dir,
        };

        let accept_ref = if nm_memory > 0 && !nm_ring.is_empty() {
            nm_ring.iter().copied().fold(f64::INFINITY, f64::min)
        } else {
            best_value
        };

        let mut improved = false;
        let mut cur_lr = lr;
        for _ in 0..hp.grad_ls_iters {
            let step_scale = cur_lr / g_norm;
            let mut trial: Vec<f64> = action
                .iter()
                .zip(step_dir.iter())
                .map(|(a, d)| a + step_scale * d)
                .collect();
            safe_project_to_feasible(challenge, state, &mut trial, sens, base_flows, hp, gram);
            let v = total_step_value(challenge, state, dps, &trial);
            if v > accept_ref + 1e-9 {
                action = trial.clone();
                if v > best_value {
                    last_gain = v - best_value;
                    best_value = v;
                    best_action = trial;
                }
                improved = true;
                lr = cur_lr * 1.4;
                if nm_memory > 0 {
                    if nm_ring.len() == nm_memory {
                        nm_ring.remove(0);
                    }
                    nm_ring.push(v);
                }
                if hp.use_momentum {
                    for (vel, g) in velocity.iter_mut().zip(grad.iter()) {
                        *vel = beta_t * *vel + g;
                    }
                }
                break;
            }
            cur_lr *= 0.5;
        }
        if !improved {
            lr *= 0.4;
            if lr < max_power * 1e-4 {
                exited_early = true;
                break;
            }
        }

        if prune_active && last_gain.is_finite() {
            let remaining = (total_limit - iters_run) as f64;
            if best_value + prune_slack * last_gain * remaining < prune_floor {
                exited_early = true;
                pruned = true;
                break;
            }
        }
    }
    if exited_early && !pruned {
        iter_pool_donate((total_limit - iters_run) as i64);
    }
    (best_action, best_value)
}

fn joint_optimize_step(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    seeds: Vec<Vec<f64>>,
    hp: &Hyperparameters,
    delta_cong: &[Vec<f64>],
    cwv_lambda: f64,
    gram: Option<&[Vec<f64>]>,
    n_core_seeds: usize,
) -> Vec<f64> {
    let prune_on = hp.pga_dom_prune_pct > 0;
    let mut incumbent = f64::NEG_INFINITY;
    let mut results: Vec<(Vec<f64>, f64)> = Vec::with_capacity(seeds.len());
    for (i, seed) in seeds.into_iter().enumerate() {
        let budget_pct = if i < n_core_seeds {
            100
        } else {
            hp.extra_seed_iters_pct
        };
        let (action, value) = projected_gradient_ascent(
            challenge, state, dps, sens, base_flows, seed, hp, delta_cong, cwv_lambda, gram,
            budget_pct, incumbent,
        );
        if prune_on && value > incumbent && sens_flow_feasible(challenge, sens, base_flows, &action) {
            incumbent = value;
        }
        results.push((action, value));
    }

    let mut best_action = vec![0.0_f64; challenge.num_batteries];
    let mut best_value = total_step_value(challenge, state, dps, &best_action);
    for (a, v) in results {
        if v > best_value && sens_flow_feasible(challenge, sens, base_flows, &a) {
            best_value = v;
            best_action = a;
        }
    }
    best_action
}

fn coordinate_polish_step(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    mut action: Vec<f64>,
    hp: &Hyperparameters,
) -> Vec<f64> {
    let n_lines_tot = sens.len();
    let limits = &challenge.network.flow_limits;
    let mut current_flows: Vec<f64> = (0..n_lines_tot)
        .map(|l| line_flow(&sens[l], &action, base_flows[l]))
        .collect();
    if !flows_within_limits(&current_flows, limits) {
        return action;
    }

    let mut best_value = total_step_value(challenge, state, dps, &action);
    for _ in 0..hp.coord_polish_passes {
        let mut improved = false;
        for b in 0..challenge.num_batteries {
            let (lo, hi) = state.action_bounds[b];
            let cur = action[b];
            let mut net_lo = lo;
            let mut net_hi = hi;
            for l in 0..challenge.network.num_lines {
                let coeff = sens[l][b];
                if coeff.abs() <= 1e-12 {
                    continue;
                }
                let without_b = current_flows[l] - coeff * cur;
                let limit = challenge.network.flow_limits[l];
                let low_at_line = (-limit - without_b) / coeff;
                let high_at_line = (limit - without_b) / coeff;
                let line_lo = low_at_line.min(high_at_line);
                let line_hi = low_at_line.max(high_at_line);
                net_lo = net_lo.max(line_lo);
                net_hi = net_hi.min(line_hi);
            }
            let span = (hi - lo).max(0.0);
            let net_span = net_hi - net_lo;
            if span <= EPS {
                continue;
            }

            let mut candidates = vec![
                0.0_f64.clamp(lo, hi),
                lo,
                hi,
                lo + 0.25 * span,
                lo + 0.50 * span,
                lo + 0.75 * span,
                (cur - 0.25 * span).clamp(lo, hi),
                (cur + 0.25 * span).clamp(lo, hi),
            ];
            if net_span > EPS {
                candidates.extend([
                    net_lo.clamp(lo, hi),
                    net_hi.clamp(lo, hi),
                    (net_lo + 0.25 * net_span).clamp(lo, hi),
                    (net_lo + 0.50 * net_span).clamp(lo, hi),
                    (net_lo + 0.75 * net_span).clamp(lo, hi),
                ]);
            }

            let mut best_b_action = cur;
            let mut best_b_value = best_value;
            for &candidate in candidates.iter() {
                let delta = candidate - cur;
                if delta.abs() <= EPS {
                    continue;
                }
                let mut feasible = true;
                for l in 0..n_lines_tot {
                    let coeff = sens[l][b];
                    if coeff == 0.0 {
                        continue;
                    }
                    let f = current_flows[l] + coeff * delta;
                    if f.abs() - limits[l] > EPS_FLOW * limits[l] {
                        feasible = false;
                        break;
                    }
                }
                if !feasible {
                    continue;
                }
                let prev = action[b];
                action[b] = candidate;
                let value = total_step_value(challenge, state, dps, &action);
                action[b] = prev;
                if value > best_b_value + 1e-9 {
                    best_b_value = value;
                    best_b_action = candidate;
                }
            }

            if (best_b_action - cur).abs() > EPS {
                let delta = best_b_action - cur;
                action[b] = best_b_action;
                for l in 0..n_lines_tot {
                    current_flows[l] += sens[l][b] * delta;
                }
                best_value = best_b_value;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    action
}

fn pairwise_perturb_step(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    mut action: Vec<f64>,
) -> Vec<f64> {
    let nb = challenge.num_batteries;
    let nl = challenge.network.num_lines;
    if nb < 2 || nl == 0 {
        return action;
    }
    let limits = &challenge.network.flow_limits;
    let t = state.time_step;

    let mut flows: Vec<f64> = (0..nl)
        .map(|l| {
            let mut f = base_flows[l];
            for b in 0..nb {
                f += sens[l][b] * action[b];
            }
            f
        })
        .collect();

    let mut tested = 0usize;
    let mut pass_improved = true;
    while pass_improved && tested < PAIR_POLISH_BUDGET {
        pass_improved = false;
        'outer: for i in 0..nb {
            let (lo_i, hi_i) = state.action_bounds[i];
            let span_i = hi_i - lo_i;
            if span_i < EPS {
                continue;
            }
            let battery_i = &challenge.batteries[i];
            let price_i = state.rt_prices[battery_i.node];
            let cur_i = action[i];
            let val_i = dp_action_value(&dps[i], battery_i, t, state.socs[i], price_i, cur_i);

            for j in (i + 1)..nb {
                if tested >= PAIR_POLISH_BUDGET {
                    break 'outer;
                }
                let (lo_j, hi_j) = state.action_bounds[j];
                let span_j = hi_j - lo_j;
                if span_j < EPS {
                    continue;
                }
                tested += 1;
                let battery_j = &challenge.batteries[j];
                let price_j = state.rt_prices[battery_j.node];
                let cur_j = action[j];
                let val_j = dp_action_value(&dps[j], battery_j, t, state.socs[j], price_j, cur_j);
                let base_pair_val = val_i + val_j;

                let mut best_pair_val = base_pair_val;
                let mut best_di = 0.0_f64;
                let mut best_dj = 0.0_f64;

                for &sign in &[1.0_f64, -1.0_f64] {
                    let cand_i = (cur_i + sign * PAIR_POLISH_ALPHA * span_i).clamp(lo_i, hi_i);
                    let cand_j = (cur_j - sign * PAIR_POLISH_ALPHA * span_j).clamp(lo_j, hi_j);
                    let di = cand_i - cur_i;
                    let dj = cand_j - cur_j;
                    if di.abs() < EPS && dj.abs() < EPS {
                        continue;
                    }

                    let mut feasible = true;
                    for l in 0..nl {
                        let f_new = flows[l] + sens[l][i] * di + sens[l][j] * dj;
                        if f_new.abs() > limits[l] * (1.0 + EPS_FLOW) + 1e-6 {
                            feasible = false;
                            break;
                        }
                    }
                    if !feasible {
                        continue;
                    }

                    let pair_val =
                        dp_action_value(&dps[i], battery_i, t, state.socs[i], price_i, cand_i)
                            + dp_action_value(
                                &dps[j],
                                battery_j,
                                t,
                                state.socs[j],
                                price_j,
                                cand_j,
                            );
                    if pair_val > best_pair_val + 1e-9 {
                        best_pair_val = pair_val;
                        best_di = di;
                        best_dj = dj;
                    }
                }

                if best_di.abs() > EPS || best_dj.abs() > EPS {
                    for l in 0..nl {
                        flows[l] += sens[l][i] * best_di + sens[l][j] * best_dj;
                    }
                    action[i] = cur_i + best_di;
                    action[j] = cur_j + best_dj;
                    pass_improved = true;
                }
            }
        }
    }
    action
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn instance_hash(challenge: &Challenge) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for row in challenge.exogenous_injections.iter() {
        for v in row.iter() {
            h ^= v.to_bits();
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn basin_hop_restart(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    actions: &mut Vec<f64>,
    hp: &Hyperparameters,
) {
    let num_b = challenge.num_batteries;
    if num_b == 0 {
        return;
    }

    let nonce_u64 = instance_hash(challenge);
    let mut rng: u64 = nonce_u64
        .wrapping_add(0x9e3779b97f4a7c15)
        .wrapping_mul(0xbf58476d1ce4e5b9)
        ^ ((state.time_step as u64).wrapping_mul(0x94d049bb133111eb));

    let k = hp.basin_hop_k.min(num_b);
    let mut spans: Vec<(f64, usize)> = (0..num_b)
        .map(|b| {
            let (lo, hi) = state.action_bounds[b];
            (hi - lo, b)
        })
        .collect();
    spans.sort_unstable_by(|a, c| c.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let pre_hop = actions.clone();
    let current_val = total_step_value(challenge, state, dps, actions);
    let scale = hp.basin_hop_scale;

    for &(span_b, b) in spans.iter().take(k) {
        if span_b < 1e-9 {
            continue;
        }
        let (lo, hi) = state.action_bounds[b];
        let u1_raw = splitmix64(&mut rng);
        let u2_raw = splitmix64(&mut rng);
        let u1 = (u1_raw as f64 + 0.5) / 18446744073709551616.0_f64;
        let u2 = (u2_raw as f64 + 0.5) / 18446744073709551616.0_f64;
        let z = (-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos();
        actions[b] = (actions[b] + z * scale * span_b).clamp(lo, hi);
    }

    joint_pair_polish(challenge, state, dps, sens, base_flows, actions, hp);

    if !sens_flow_feasible(challenge, sens, base_flows, actions) {
        *actions = pre_hop;
        return;
    }
    let new_val = total_step_value(challenge, state, dps, actions);
    if new_val <= current_val + 1e-9 {
        *actions = pre_hop;
    }
}

fn joint_pair_polish(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    actions: &mut Vec<f64>,
    hp: &Hyperparameters,
) {
    let num_b = challenge.num_batteries;
    let num_l = challenge.network.flow_limits.len();
    if num_b < 2 {
        return;
    }
    let t = state.time_step;
    let limits = &challenge.network.flow_limits;
    let mut flows = vec![0.0_f64; num_l];
    for l in 0..num_l {
        let mut f = base_flows[l];
        for b in 0..num_b {
            f += sens[l][b] * actions[b];
        }
        flows[l] = f;
    }
    let pair_budget = hp.joint_pair_budget.max(1);
    let early_exit_k = hp.joint_pair_early_exit_k;

    let pair_order: Vec<(usize, usize)> = {
        let total = num_b * num_b.saturating_sub(1) / 2;
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(total);
        for i in 0..num_b {
            for j in (i + 1)..num_b {
                pairs.push((i, j));
            }
        }
        if hp.pair_price_sorted {
            let mut scored: Vec<(usize, usize, f64)> = pairs
                .into_iter()
                .map(|(i, j)| {
                    let price_i = state.rt_prices[challenge.batteries[i].node];
                    let price_j = state.rt_prices[challenge.batteries[j].node];
                    let (lo_i, hi_i) = state.action_bounds[i];
                    let (lo_j, hi_j) = state.action_bounds[j];
                    let span_i = hi_i - lo_i;
                    let span_j = hi_j - lo_j;
                    let score = (price_i - price_j).abs() * span_i.min(span_j);
                    (i, j, score)
                })
                .collect();
            scored.sort_unstable_by(|a, b| {
                b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.into_iter().map(|(i, j, _)| (i, j)).collect()
        } else {
            pairs
        }
    };

    let mut improved = true;
    let mut passes = 0usize;
    while improved {
        if hp.pair_alpha_interval {
            passes += 1;
            if passes > hp.pair_alpha_max_passes {
                break;
            }
        }
        improved = false;
        let mut tested = 0usize;
        let mut no_imp_streak = 0usize;
        'outer: for &(i, j) in pair_order.iter() {
            if tested >= pair_budget {
                break 'outer;
            }
            tested += 1;
            let batt_i = &challenge.batteries[i];
            let price_i = state.rt_prices[batt_i.node];
            let soc_i = state.socs[i];
            let (lo_i, hi_i) = state.action_bounds[i];
            let cur_i = actions[i];
            let span_i = hi_i - lo_i;
            let batt_j = &challenge.batteries[j];
            let price_j = state.rt_prices[batt_j.node];
            let soc_j = state.socs[j];
            let (lo_j, hi_j) = state.action_bounds[j];
            let cur_j = actions[j];
            let span_j = hi_j - lo_j;
            let base_val = dp_action_value(&dps[i], batt_i, t, soc_i, price_i, cur_i)
                + dp_action_value(&dps[j], batt_j, t, soc_j, price_j, cur_j);
            let mut best_val = base_val;
            let mut best_i = cur_i;
            let mut best_j = cur_j;

            if hp.pair_alpha_interval && span_i > 1e-12 && span_j > 1e-12 {
                let mut alpha_lo = -(cur_i - lo_i) / span_i;
                let mut alpha_hi = (hi_i - cur_i) / span_i;
                alpha_lo = alpha_lo.max((cur_j - hi_j) / span_j);
                alpha_hi = alpha_hi.min((cur_j - lo_j) / span_j);
                for l in 0..num_l {
                    let limit = limits[l];
                    if limit <= 1e-6 {
                        continue;
                    }
                    let cl = sens[l][i] * span_i - sens[l][j] * span_j;
                    if cl.abs() < 1e-12 {
                        continue;
                    }
                    if cl > 0.0 {
                        alpha_hi = alpha_hi.min((limit - flows[l]) / cl);
                        alpha_lo = alpha_lo.max((-limit - flows[l]) / cl);
                    } else {
                        alpha_hi = alpha_hi.min((-limit - flows[l]) / cl);
                        alpha_lo = alpha_lo.max((limit - flows[l]) / cl);
                    }
                }
                if alpha_hi <= alpha_lo + 1e-10 {
                    no_imp_streak += 1;
                    if early_exit_k > 0 && no_imp_streak >= early_exit_k {
                        break 'outer;
                    }
                    continue;
                }

                let accept_eps = (base_val.abs() * 1e-7).max(1e-9);

                let n_samp = hp.pair_alpha_n_samp.max(2);
                let step = (alpha_hi - alpha_lo) / (n_samp - 1) as f64;
                for k in 0..n_samp {
                    let alpha = alpha_lo + k as f64 * step;
                    if alpha.abs() < 1e-10 {
                        continue;
                    }
                    let cand_i = (cur_i + alpha * span_i).clamp(lo_i, hi_i);
                    let cand_j = (cur_j - alpha * span_j).clamp(lo_j, hi_j);
                    let val = dp_action_value(&dps[i], batt_i, t, soc_i, price_i, cand_i)
                        + dp_action_value(&dps[j], batt_j, t, soc_j, price_j, cand_j);
                    if val > best_val + accept_eps {
                        best_val = val;
                        best_i = cand_i;
                        best_j = cand_j;
                    }
                }
            } else {
                for &alpha in &[-0.5_f64, -0.25, 0.25, 0.5] {
                    let cand_i = (cur_i + alpha * span_i).clamp(lo_i, hi_i);
                    let cand_j = (cur_j - alpha * span_j).clamp(lo_j, hi_j);
                    let delta_i = cand_i - cur_i;
                    let delta_j = cand_j - cur_j;
                    let mut feasible = true;
                    for l in 0..num_l {
                        let limit = limits[l];
                        if limit <= 1e-6 {
                            continue;
                        }
                        let f_new = flows[l] + sens[l][i] * delta_i + sens[l][j] * delta_j;
                        if f_new.abs() > limit {
                            feasible = false;
                            break;
                        }
                    }
                    if feasible {
                        let val = dp_action_value(&dps[i], batt_i, t, soc_i, price_i, cand_i)
                            + dp_action_value(&dps[j], batt_j, t, soc_j, price_j, cand_j);
                        if val > best_val + 1e-9 {
                            best_val = val;
                            best_i = cand_i;
                            best_j = cand_j;
                        }
                    }
                }
            }

            if (best_i - cur_i).abs() > EPS || (best_j - cur_j).abs() > EPS {
                let delta_i = best_i - cur_i;
                let delta_j = best_j - cur_j;
                actions[i] = best_i;
                actions[j] = best_j;
                for l in 0..num_l {
                    flows[l] += sens[l][i] * delta_i + sens[l][j] * delta_j;
                }
                improved = true;
                if hp.pair_alpha_interval {

                    no_imp_streak = 0;
                } else {
                    break 'outer;
                }
            } else {
                no_imp_streak += 1;
                if early_exit_k > 0 && no_imp_streak >= early_exit_k {
                    break 'outer;
                }
            }
        }
    }
}

fn da_greedy_rollout_action(challenge: &Challenge, state: &State, b: usize, step: usize) -> f64 {
    let node = challenge.batteries[b].node;
    let da = &challenge.market.day_ahead_prices;
    let current = da[step][node];
    let look_end = (step + 12).min(challenge.num_steps);
    let count = look_end.saturating_sub(step + 1) as f64;
    let avg = if count > 0.0 {
        ((step + 1)..look_end).map(|s| da[s][node]).sum::<f64>() / count
    } else {
        current
    };
    let (lo, hi) = state.action_bounds[b];
    if current < avg * 0.9 {
        lo * 0.5
    } else if current > avg * 1.1 {
        hi * 0.5
    } else {
        0.0
    }
}

fn mpc_terminal_soc_value(
    challenge: &Challenge,
    state: &State,
    b: usize,
    horizon_end: usize,
) -> f64 {
    const TERM_LOOK: usize = 12;
    let bat = &challenge.batteries[b];
    let available = (state.socs[b] - bat.soc_min_mwh).max(0.0);
    if available < 1e-9 {
        return 0.0;
    }
    let da = &challenge.market.day_ahead_prices;
    let end = (horizon_end + TERM_LOOK).min(challenge.num_steps);
    if end <= horizon_end {
        return 0.0;
    }
    let node = bat.node;
    let count = (end - horizon_end) as f64;
    let avg_price: f64 = (horizon_end..end).map(|s| da[s][node]).sum::<f64>() / count;
    let power = (available * bat.efficiency_discharge / DELTA_T).min(bat.power_discharge_mw);
    let revenue = power * avg_price * DELTA_T;
    let tx = KAPPA_TX * power * DELTA_T;
    let deg_base = (power * DELTA_T) / bat.capacity_mwh;
    let deg = KAPPA_DEG * deg_base.powi(2);
    (revenue - tx - deg).max(0.0)
}

fn mpc_eval_action(
    challenge: &Challenge,
    state: &State,
    b: usize,
    u0: f64,
    t: usize,
    horizon: usize,
) -> f64 {
    let n_bat = challenge.num_batteries;
    let da = &challenge.market.day_ahead_prices;
    let h_eff = horizon.min(challenge.num_steps.saturating_sub(t));
    let mut sim = state.clone();
    let mut total = 0.0f64;
    for h in 0..h_eff {
        let step = t + h;
        let mut action = vec![0.0f64; n_bat];
        action[b] = if h == 0 {
            u0
        } else {
            da_greedy_rollout_action(challenge, &sim, b, step)
        };
        action[b] = action[b].clamp(sim.action_bounds[b].0, sim.action_bounds[b].1);
        let step_profit = challenge.compute_profit(&sim, &action);
        let next_prices = da[(step + 1).min(da.len() - 1)].clone();
        match challenge.take_step(&sim, &action, NextRTPrices::Override(next_prices)) {
            Ok(next_sim) => {
                total += step_profit;
                sim = next_sim;
            }
            Err(_) => return f64::NEG_INFINITY,
        }
    }
    total += mpc_terminal_soc_value(challenge, &sim, b, t + h_eff);
    total
}

fn policy(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    coupling_prems: &[Vec<f64>],
    hp: &Hyperparameters,
    delta_cong: &[Vec<f64>],
    cwv_lambda: f64,
    gram: Option<&OnceLock<Vec<Vec<f64>>>>,
    pt: Option<&[Vec<f64>]>,
    pt_raw: Option<&[Vec<f64>]>,
    flow_cache: Option<&Mutex<ExogenousFlowCache>>,
    terminal_discount: Option<&[f64]>,
    queue_bids: Option<&[Option<QueueBid<'_>>]>,
) -> Result<Vec<f64>> {
    let t = state.time_step;
    let n_steps = challenge.num_steps;
    let n_remaining = n_steps.saturating_sub(t);
    if n_remaining == 0 {
        return Ok(vec![0.0; challenge.num_batteries]);
    }

    let step_cand = if hp.use_block_lp && hp.step_seg_k > 0 {
        solve_step_lp(challenge, state, dps, sens, hp, None, flow_cache, terminal_discount, queue_bids, None).or_else(|| {
            if !capstone_dispatch_refinement(challenge, hp)
                || hp.search_dispatch_segments == Some(1)
            {
                return None;
            }
            let mut hp_step = *hp;
            hp_step.step_seg_k = 1;
            hp_step.search_dispatch_segments = None;
            solve_step_lp(challenge, state, dps, sens, &hp_step, None, flow_cache, terminal_discount, queue_bids, None)
        })
    } else {
        None
    };
    if hp.use_block_lp {
        if let Some(cand) = step_cand.or_else(|| if hp.step_seg_k > 0 { None } else { block_plan_action(
            challenge, state, dps, sens, coupling_prems, hp, pt, pt_raw, t, n_steps,
        ) }) {
            let mut history = history_lock().lock().unwrap();
            if t == 0 || history.num_nodes != challenge.network.num_nodes {
                history.num_nodes = challenge.network.num_nodes;
                history.values = vec![Vec::new(); challenge.network.num_nodes];
                history.residuals = vec![Vec::new(); challenge.network.num_nodes];
            }
            for node in 0..challenge.network.num_nodes {
                history.values[node].push(state.rt_prices[node]);
                history.residuals[node]
                    .push(state.rt_prices[node] - challenge.market.day_ahead_prices[t][node]);
            }
            drop(history);
            if hp.blk_polish == 0 {
                return Ok(cand);
            }
            let zero = vec![0.0_f64; challenge.num_batteries];
            let base_flows = compute_flows(challenge, state, &zero);
            let v0 = total_step_value(challenge, state, dps, &cand);
            let mut r = cand.clone();
            if (hp.blk_polish & 1) != 0 {
                let mut h = *hp;
                h.coord_polish_passes = h.coord_polish_passes.max(1);
                r = coordinate_polish_step(challenge, state, dps, sens, &base_flows, r, &h);
            }
            if (hp.blk_polish & 2) != 0 {
                let pre = r.clone();
                joint_pair_polish(challenge, state, dps, sens, &base_flows, &mut r, hp);
                if !sens_flow_feasible(challenge, sens, &base_flows, &r) {
                    r = pre;
                }
            }
            if (hp.blk_polish & 4) != 0 {
                basin_hop_restart(challenge, state, dps, sens, &base_flows, &mut r, hp);
            }
            if is_flow_feasible(challenge, state, &r)
                && total_step_value(challenge, state, dps, &r) > v0
            {
                return Ok(r);
            }
            return Ok(cand);
        }
    }

    let eta_rt = ETA_CHARGE * ETA_DISCHARGE;
    let horizon = hp.lookahead_horizon.min(n_remaining);
    let mut target = vec![0.0_f64; challenge.num_batteries];

    let friction = 2.0 * KAPPA_TX;
    let hours_left = (n_remaining as f64) * DELTA_T;
    let allow_charge = hours_left >= 1.5;

    let mut soc_ranks: Vec<(f64, usize)> = challenge
        .batteries
        .iter()
        .enumerate()
        .map(|(b, battery)| (relative_soc_pressure(battery, state.socs[b]), b))
        .collect();
    soc_ranks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut terminal_rank = vec![challenge.num_batteries; challenge.num_batteries];
    for (rank, &(_, b)) in soc_ranks.iter().enumerate() {
        terminal_rank[b] = rank;
    }

    let mut history = history_lock().lock().unwrap();
    if state.time_step == 0 || history.num_nodes != challenge.network.num_nodes {
        history.num_nodes = challenge.network.num_nodes;
        history.values = vec![Vec::new(); challenge.network.num_nodes];
        history.residuals = vec![Vec::new(); challenge.network.num_nodes];
    }
    let mut rt_bands = vec![None; challenge.network.num_nodes];
    let mut residual_shift = vec![0.0_f64; challenge.network.num_nodes];
    for node in 0..challenge.network.num_nodes {
        if history.values[node].len() >= 16 {
            let mut sorted = history.values[node].clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let q15 = percentile(&sorted, 15, 100);
            let q85 = percentile(&sorted, 85, 100);
            if q85 - q15 > 2.0 {
                rt_bands[node] = Some((q15, q85));
            }
        }
        if history.residuals[node].len() >= 8 {
            let mut sorted = history.residuals[node].clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = percentile(&sorted, 50, 100);
            let recent = *history.residuals[node].last().unwrap_or(&median);
            residual_shift[node] = (0.65 * median + 0.35 * recent).clamp(-25.0, 25.0);
        }
    }

    for (b, battery) in challenge.batteries.iter().enumerate() {
        let node = battery.node;
        let current_price = state.rt_prices[node];
        let (u_min, u_max) = state.action_bounds[b];

        let end = (t + horizon).min(n_steps);
        let mut future: Vec<f64> = Vec::with_capacity(end - t);
        let shift = if pt.is_some() { 0.0 } else { residual_shift[node] };
        for tau in t..end {
            future.push(plan_price(challenge, pt, tau, node) + shift);
        }
        future.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let n = future.len();
        let q_low_idx = n / 4;
        let q_high_idx = ((3 * n) / 4).min(n - 1);
        let q_low = future[q_low_idx];
        let q_high = future[q_high_idx];
        let price_band = (q_high - q_low).abs();

        let charge_max = q_high * eta_rt - friction;
        let discharge_min = q_low / eta_rt + friction;

        let discharge_steps_to_min = if u_max > EPS {
            let withdrawable_mwh = (state.socs[b] - battery.soc_min_mwh).max(0.0);
            let mwh_per_step = u_max * DELTA_T / ETA_DISCHARGE;
            (withdrawable_mwh / mwh_per_step).ceil() as usize
        } else {
            usize::MAX
        };
        let terminal_drain = n_remaining <= discharge_steps_to_min.saturating_add(1);
        let rank_frac = (terminal_rank[b] as f64 + 1.0) / (challenge.num_batteries.max(1) as f64);
        let early_terminal_drain = n_remaining <= 48
            && u_max > 0.0
            && relative_soc_pressure(battery, state.socs[b]) > 0.35
            && rank_frac <= 0.55
            && current_price > KAPPA_TX;

        let mut a = 0.0_f64;
        if terminal_drain && u_max > 0.0 && current_price > friction {
            a = u_max;
        } else if early_terminal_drain {
            let urgency = (1.0 - n_remaining as f64 / 48.0).clamp(0.0, 1.0);
            let fullness = relative_soc_pressure(battery, state.socs[b]);
            let rank_boost = (0.65 - rank_frac).max(0.0);
            let fraction = (0.25 + 0.55 * urgency + 0.35 * fullness + 0.25 * rank_boost)
                .clamp(0.35, 1.0);
            a = u_max * fraction;
        } else if u_max > 0.0 && current_price > discharge_min {
            let fraction = edge_sized_fraction(current_price - discharge_min, price_band);
            a = u_max * fraction;
        } else if allow_charge && u_min < 0.0 && current_price < charge_max {
            let fraction = edge_sized_fraction(charge_max - current_price, price_band);
            a = u_min * fraction;
        }

        if let Some((rt_low, rt_high)) = rt_bands[node] {
            let rt_band = (rt_high - rt_low).max(price_band).max(5.0);
            if u_max > 0.0 && current_price > rt_high + friction {
                let fraction = edge_sized_fraction(current_price - rt_high - friction, rt_band);
                let spike_action = u_max * fraction;
                if spike_action.abs() > a.abs() || a < 0.0 {
                    a = spike_action;
                }
            } else if allow_charge && u_min < 0.0 && current_price < rt_low * eta_rt - friction {
                let fraction =
                    edge_sized_fraction(rt_low * eta_rt - friction - current_price, rt_band);
                let dip_action = u_min * fraction;
                if dip_action.abs() > a.abs() || a > 0.0 {
                    a = dip_action;
                }
            }
        }

        let eff_price = current_price + coupling_prems[t][b];
        let dp_action = pick_dp_action(
            &dps[b],
            battery,
            t,
            state.socs[b],
            eff_price,
            state.action_bounds[b],
            hp,
        );
        if dp_action_value(&dps[b], battery, t, state.socs[b], eff_price, dp_action)
            > dp_action_value(&dps[b], battery, t, state.socs[b], eff_price, a) + EPS
        {
            a = dp_action;
        }

        if hp.use_mpc_lookahead && (u_max > EPS || u_min < -EPS) {
            let u_scale = u_max.max((-u_min).max(0.0));
            let thr = hp.mpc_pivot_threshold * u_scale;
            let pivot_amp = thr <= 0.0 || a.abs() >= thr;
            let pivot_rt = hp.mpc_use_rt_gate
                && rt_bands[node].map_or(false, |(rt_low, rt_high)| {
                    (u_max > EPS && current_price > rt_high + friction)
                        || (allow_charge && u_min < -EPS
                            && current_price < rt_low * eta_rt - friction)
                });
            if pivot_amp || pivot_rt {
                let n = hp.mpc_n_cand;
                let mut best_val = f64::NEG_INFINITY;
                let mut best_u = a;
                for i in 0..n {
                    let u = if n <= 1 {
                        a
                    } else {
                        (u_min + (u_max - u_min) * i as f64 / (n - 1) as f64)
                            .clamp(u_min, u_max)
                    };
                    let val = mpc_eval_action(challenge, state, b, u, t, hp.mpc_horizon);
                    if val > best_val {
                        best_val = val;
                        best_u = u;
                    }
                }
                a = best_u;
            }
        }

        target[b] = a;
    }

    for node in 0..challenge.network.num_nodes {
        history.values[node].push(state.rt_prices[node]);
        history.residuals[node]
            .push(state.rt_prices[node] - challenge.market.day_ahead_prices[t][node]);
    }
    drop(history);

    clamp_to_bounds(&mut target, &state.action_bounds);

    let dp_seed: Vec<f64> = (0..challenge.num_batteries)
        .map(|b| {
            let battery = &challenge.batteries[b];
            pick_dp_action(
                &dps[b],
                battery,
                t,
                state.socs[b],
                state.rt_prices[battery.node],
                state.action_bounds[b],
                hp,
            )
        })
        .collect();

    let zero = vec![0.0_f64; challenge.num_batteries];
    let gram = gram.map(|cache| cache.get_or_init(|| build_gram(sens)).as_slice());
    let base_flows = compute_flows(challenge, state, &zero);

    let mut result = if hp.use_dual_dispatch {

        admm_dispatch(challenge, state, dps, sens, &base_flows, &target, hp)
    } else {
        let mut extra_seeds: Vec<Vec<f64>> = Vec::new();
        if (hp.extra_seed_mode & 1) != 0 {
            let prices = &state.rt_prices;
            let arb_threshold = if prices.is_empty() {
                0.0
            } else {
                prices.iter().sum::<f64>() / prices.len() as f64
            };
            extra_seeds.push(
                (0..challenge.num_batteries)
                    .map(|b| {
                        let node = challenge.batteries[b].node;
                        let (lo, hi) = state.action_bounds[b];
                        if prices[node] > arb_threshold { hi } else { lo }
                    })
                    .collect::<Vec<f64>>(),
            );
        }
        if (hp.extra_seed_mode & 2) != 0 {
            extra_seeds.push(
                (0..challenge.num_batteries)
                    .map(|b| {
                        let (lo, hi) = state.action_bounds[b];
                        (lo + hi - target[b]).clamp(lo, hi)
                    })
                    .collect::<Vec<f64>>(),
            );
        }
        if (hp.extra_seed_mode & 4) != 0 {
            extra_seeds.push(
                (0..challenge.num_batteries)
                    .map(|b| {
                        let node = challenge.batteries[b].node;
                        let (lo, hi) = state.action_bounds[b];
                        let price_now = plan_price(challenge, pt, t, node);
                        let price_prev = plan_price(challenge, pt, t.saturating_sub(1), node);
                        if price_now >= price_prev { hi } else { lo }
                    })
                    .collect::<Vec<f64>>(),
            );
        }
        if (hp.extra_seed_mode & 8) != 0 {
            let w = hp.rollout_window.max(2);
            let end = (t + w).min(n_steps);
            extra_seeds.push(
                (0..challenge.num_batteries)
                    .map(|b| {
                        let node = challenge.batteries[b].node;
                        let (lo, hi) = state.action_bounds[b];
                        if end <= t {
                            return 0.0_f64;
                        }
                        let mut window: Vec<f64> =
                            (t..end).map(|tau| plan_price(challenge, pt, tau, node)).collect();
                        window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        let local_threshold = percentile(&window, 75, 100);
                        if plan_price(challenge, pt, t, node) > local_threshold { hi } else { lo }
                    })
                    .collect::<Vec<f64>>(),
            );
        }

        if (hp.extra_seed_mode & 16) != 0 {
            let prices = &state.rt_prices;
            let arb_threshold = if prices.is_empty() {
                0.0
            } else {
                prices.iter().sum::<f64>() / prices.len() as f64
            };
            extra_seeds.push(
                (0..challenge.num_batteries)
                    .map(|b| {
                        let node = challenge.batteries[b].node;
                        let (lo, hi) = state.action_bounds[b];
                        if prices[node] > arb_threshold { lo } else { hi }
                    })
                    .collect::<Vec<f64>>(),
            );
        }
        if (hp.extra_seed_mode & 32) != 0 {
            let prices = &state.rt_prices;
            let arb_threshold = if prices.is_empty() {
                0.0
            } else {
                let mut sorted = prices.to_vec();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                percentile(&sorted, 75, 100)
            };
            extra_seeds.push(
                (0..challenge.num_batteries)
                    .map(|b| {
                        let node = challenge.batteries[b].node;
                        let (lo, hi) = state.action_bounds[b];
                        if prices[node] > arb_threshold { hi } else { lo }
                    })
                    .collect::<Vec<f64>>(),
            );
        }

        let mut seeds = match hp.seed_order_mode {
            1 => vec![target, zero.clone(), dp_seed],
            2 => vec![dp_seed, zero.clone(), target],
            _ => vec![target, dp_seed, zero.clone()],
        };
        seeds.truncate(hp.num_seeds.max(1));
        let n_core_seeds = seeds.len();
        seeds.extend(extra_seeds);
        let pga_result = joint_optimize_step(
            challenge, state, dps, sens, &base_flows, seeds, hp, delta_cong, cwv_lambda, gram,
            n_core_seeds,
        );
        let pga_val = total_step_value(challenge, state, dps, &pga_result);
        let mut r = pga_result;

        if hp.use_lp_dispatch {
            if let Some(mut lp_act) = lp_dispatch_step(challenge, state, dps, sens, &base_flows, hp) {
                safe_project_to_feasible(challenge, state, &mut lp_act, sens, &base_flows, hp, None);
                if is_flow_feasible(challenge, state, &lp_act) {
                    let lp_val = total_step_value(challenge, state, dps, &lp_act);
                    if lp_val > pga_val {
                        r = lp_act;
                    }
                }
            }
        }
        r
    };

    if hp.use_pair_polish {
        result = pairwise_perturb_step(challenge, state, dps, sens, &base_flows, result);
    }
    result = coordinate_polish_step(challenge, state, dps, sens, &base_flows, result, hp);

    if hp.use_joint_pair_polish {
        let pre_polish = result.clone();
        joint_pair_polish(challenge, state, dps, sens, &base_flows, &mut result, hp);
        if !sens_flow_feasible(challenge, sens, &base_flows, &result) {
            result = pre_polish;
        }
    }

    if hp.use_joint_triplet_polish {
        let pre_triplet = result.clone();
        joint_triplet_polish(challenge, state, dps, sens, &base_flows, &mut result, hp);
        if !sens_flow_feasible(challenge, sens, &base_flows, &result) {
            result = pre_triplet;
        }
    }

    if hp.use_basin_hop {
        basin_hop_restart(challenge, state, dps, sens, &base_flows, &mut result, hp);
    }

    if !is_flow_feasible(challenge, state, &result) {
        if hp.use_fallback_project {
            safe_project_to_feasible(challenge, state, &mut result, sens, &base_flows, hp, gram);
            let keep = is_flow_feasible(challenge, state, &result)
                && total_step_value(challenge, state, dps, &result)
                    > total_step_value(challenge, state, dps, &zero);
            if !keep {
                result = zero;
            }
        } else {
            result = zero;
        }
    }
    Ok(result)
}

fn causal_price_table(challenge: &Challenge, scale: f64) -> Vec<Vec<f64>> {
    let n_t = challenge.num_steps;
    let net = &challenge.network;
    let n_n = net.num_nodes;
    let mean_half_normal = 0.398_942_280_401_432_7_f64;
    let mut table: Vec<Vec<f64>> = challenge.market.day_ahead_prices.clone();
    for t in 1..n_t {
        let flows = super::grid_inputs::row(challenge,t - 1);
        let mut p_free = vec![1.0_f64; n_n];
        for (l, &f) in flows.iter().enumerate() {
            let lim = net.congestion_threshold * net.flow_limits[l];
            if lim <= 0.0 {
                continue;
            }
            let p = (f.abs() / lim).powf(10.0).min(1.0);
            if p <= 0.0 {
                continue;
            }
            let (a, b) = net.lines[l];
            p_free[a] *= 1.0 - p;
            p_free[b] *= 1.0 - p;
        }
        for i in 0..n_n {
            table[t][i] += scale * 20.0 * mean_half_normal * (1.0 - p_free[i]);
        }
    }
    table
}

fn build_dp_derate(challenge: &Challenge, sens: &[Vec<f64>], hp: &Hyperparameters) -> Vec<Vec<[f64; 2]>> {
    let n_b = challenge.num_batteries;
    let n_t = challenge.num_steps;
    let n_l = sens.len();
    let limits = &challenge.network.flow_limits;
    let scale = if hp.dp_derate_scale > 0.0 { hp.dp_derate_scale } else { 1.0 };
    let floor = hp.dp_derate_floor.clamp(0.0, 1.0);
    let mut reach = vec![0.0_f64; n_l];
    for l in 0..n_l {
        for b in 0..n_b {
            let bat = &challenge.batteries[b];
            reach[l] += sens[l][b].abs() * bat.power_charge_mw.max(bat.power_discharge_mw);
        }
    }
    let mut out = vec![vec![[1.0_f64; 2]; n_t]; n_b];
    if hp.dp_derate_mode == 4 || hp.dp_derate_mode == 5 {
        let mut agg = vec![0.0_f64; n_l];
        for l in 0..n_l {
            for b in 0..n_b {
                agg[l] += sens[l][b] * challenge.batteries[b].power_discharge_mw;
            }
        }
        let mut al_d_all = vec![0.0_f64; n_t];
        let mut al_c_all = vec![0.0_f64; n_t];
        for t in 0..n_t {
            let f = super::grid_inputs::row(challenge,t);
            let mut ad = f64::INFINITY;
            let mut ac = f64::INFINITY;
            for l in 0..n_l {
                let lim = limits[l];
                let g = agg[l];
                if lim <= 1e-6 || g.abs() <= 1e-9 {
                    continue;
                }
                let up = (lim - f[l]).max(0.0);
                let dn = (lim + f[l]).max(0.0);
                if g > 0.0 {
                    ad = ad.min(up / g);
                    ac = ac.min(dn / g);
                } else {
                    ad = ad.min(dn / -g);
                    ac = ac.min(up / -g);
                }
            }
            al_d_all[t] = ad;
            al_c_all[t] = ac;
        }
        if hp.dp_derate_scale < 0.0 {
            let gamma = -hp.dp_derate_scale;
            let med = |v: &Vec<f64>| -> f64 {
                let mut w: Vec<f64> = v.iter().map(|x| x.min(1e6)).collect();
                w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
                w[w.len() / 2].max(1e-9)
            };
            let (md, mc) = (med(&al_d_all), med(&al_c_all));
            let level = if floor > 0.0 { floor } else { 0.55 };
            for t in 0..n_t {
                let dd = (level * (al_d_all[t].min(1e6) / md).powf(gamma)).clamp(0.15, 1.0);
                let dc = (level * (al_c_all[t].min(1e6) / mc).powf(gamma)).clamp(0.15, 1.0);
                for b in 0..n_b {
                    out[b][t] = [dc, dd];
                }
            }
            return out;
        }
        for t in 0..n_t {
            let (mut ad, mut ac) = (al_d_all[t], al_c_all[t]);
            if hp.dp_derate_mode == 5 {
                let m = 0.5 * (ad.min(1.0) + ac.min(1.0));
                ad = m;
                ac = m;
            }
            let dd = (ad * scale).clamp(floor, 1.0);
            let dc = (ac * scale).clamp(floor, 1.0);
            for b in 0..n_b {
                out[b][t] = [dc, dd];
            }
        }
        return out;
    }
    let mut room_pos = vec![1.0_f64; n_l];
    let mut room_neg = vec![1.0_f64; n_l];
    for t in 0..n_t {
        let f = super::grid_inputs::row(challenge,t);
        for l in 0..n_l {
            let lim = limits[l];
            if lim <= 1e-6 || reach[l] <= 1e-9 {
                room_pos[l] = 1.0;
                room_neg[l] = 1.0;
                continue;
            }
            if hp.dp_derate_mode >= 2 {
                room_pos[l] = ((lim - f[l]).max(0.0) / reach[l]).min(1.0);
                room_neg[l] = ((lim + f[l]).max(0.0) / reach[l]).min(1.0);
            } else {
                let r = ((lim - f[l].abs()).max(0.0) / reach[l]).min(1.0);
                room_pos[l] = r;
                room_neg[l] = r;
            }
        }
        for b in 0..n_b {
            let mut wsum = 0.0_f64;
            let mut acc_d = 0.0_f64;
            let mut acc_c = 0.0_f64;
            for l in 0..n_l {
                let w = sens[l][b].abs();
                if w <= 1e-6 || limits[l] <= 1e-6 {
                    continue;
                }
                wsum += w;
                if sens[l][b] >= 0.0 {
                    acc_d += w * room_pos[l];
                    acc_c += w * room_neg[l];
                } else {
                    acc_d += w * room_neg[l];
                    acc_c += w * room_pos[l];
                }
            }
            let (dc, dd) = if wsum > 1e-12 { (acc_c / wsum, acc_d / wsum) } else { (1.0, 1.0) };
            out[b][t] = [(dc * scale).clamp(floor, 1.0), (dd * scale).clamp(floor, 1.0)];
        }
    }
    if hp.dp_derate_mode >= 3 {
        for b in 0..n_b {
            let mut m = [0.0_f64; 2];
            for t in 0..n_t {
                m[0] += out[b][t][0];
                m[1] += out[b][t][1];
            }
            let k = n_t.max(1) as f64;
            let avg = [m[0] / k, m[1] / k];
            for t in 0..n_t {
                out[b][t] = avg;
            }
        }
    }
    out
}

struct LocalPair {
    i: usize,
    j: usize,
    left: f64,
    wear: f64,
}

impl LocalPair {
    fn new(i: usize, j: usize, a: &Battery, b: &Battery) -> Option<Self> {
        if a.node != b.node || a.efficiency_charge != b.efficiency_charge
            || a.efficiency_discharge != b.efficiency_discharge
        {
            return None;
        }
        let x = a.capacity_mwh;
        let y = b.capacity_mwh;
        Some(Self { i, j, left: x / (x + y), wear: x * x / (x * x + y * y) })
    }

    fn balance(&self, c: &Challenge, s: &State, action: &mut [f64]) {
        let (i, j) = (self.i, self.j);
        let (x, y) = (action[i], action[j]);
        let sum = x + y;
        if x * y < 0.0 || sum.abs() < 1e-7 {
            return;
        }
        let (lo_i, hi_i) = s.action_bounds[i];
        let (lo_j, hi_j) = s.action_bounds[j];
        let lo = lo_i.max(sum - hi_j).max(sum.min(0.0));
        let hi = hi_i.min(sum - lo_j).min(sum.max(0.0));
        if hi - lo <= 1e-7 {
            return;
        }
        let mut target = self.wear * sum;
        if s.time_step + 1 < c.num_steps {
            let a = &c.batteries[i];
            let rate = if sum > 0.0 { a.efficiency_discharge } else { 1.0 / a.efficiency_charge };
            let gap = s.socs[i] - self.left * (s.socs[i] + s.socs[j]);
            let aligned = self.left * sum + gap * rate / DELTA_T;
            if (target - x) * (aligned - x) <= 0.0 {
                return;
            }
            if (aligned - x).abs() < (target - x).abs() {
                target = aligned;
            }
        }
        let u = target.clamp(lo, hi);
        let v = sum - u;
        if (u - x).abs() > 1e-7 && v >= lo_j && v <= hi_j {
            action[i] = u;
            action[j] = v;
        }
    }
}

fn capstone_problem(challenge: &Challenge) -> bool {
    if challenge.network.num_nodes > 150 && pilot_fleet::is_compact(challenge) {
        return true;
    }
    (
        challenge.num_batteries,
        challenge.num_steps,
        challenge.network.num_nodes,
        challenge.network.num_lines,
    ) == (if super::NODE_FLEET.with(|v| v.get()!=0) { challenge.num_batteries } else { 100 }, 192, 150, 300)
}

fn capstone_pilot_path(challenge: &Challenge, hp: &Hyperparameters) -> bool {
    capstone_problem(challenge)
        && hp.pilot_paths == 2
        && hp.pilot_mean_path == 0
        && hp.pilot_iters == 2
}

fn capstone_dispatch_refinement(challenge: &Challenge, hp: &Hyperparameters) -> bool {
    capstone_problem(challenge)
        && (hp.search_dispatch_segments.is_some()
            || (hp.step_seg_k == 4 && capstone_pilot_path(challenge, hp)))
}

const QUEUE_LEVELS: usize = 25;
const QUEUE_PRICE_CASES: usize = 5;

struct CorridorQueue {
    members: Vec<(usize, f64)>,
    energy_per_knot: f64,
    adjustment: Vec<[f64; QUEUE_LEVELS]>,
}

struct SharedQueues {
    start: usize,
    strength: f64,
    regions: Vec<CorridorQueue>,
}

#[derive(Clone, Copy)]
struct QueueBid<'a> {
    values: &'a [f64; QUEUE_LEVELS],
    energy: f64,
    per_knot: f64,
    participation: f64,
    strength: f64,
    limit: f64,
}

#[inline(always)]
fn queue_interpolate(row: &[f64; QUEUE_LEVELS], pos: f64) -> f64 {
    let pos = pos.clamp(0.0, (QUEUE_LEVELS - 1) as f64);
    let low = (pos as usize).min(QUEUE_LEVELS - 2);
    let w = pos - low as f64;
    row[low] * (1.0 - w) + row[low + 1] * w
}

impl QueueBid<'_> {
    fn change(self, movement: f64) -> f64 {
        let old = queue_interpolate(self.values, self.energy / self.per_knot);
        let next = queue_interpolate(
            self.values,
            (self.energy + movement * self.participation) / self.per_knot,
        );
        let bound = self.limit * movement.abs();
        (self.strength * (next - old)).clamp(-bound, bound)
    }
}

fn queue_backup(
    row: &mut [f64; QUEUE_LEVELS],
    next: &[f64; QUEUE_LEVELS],
    step: f64,
    prices: &[(f64, f64); QUEUE_PRICE_CASES],
    limits: &[[f64; 2]; QUEUE_PRICE_CASES],
) {
    let capacity = step * (QUEUE_LEVELS - 1) as f64;
    for (i, value) in row.iter_mut().enumerate() {
        let energy = i as f64 * step;
        let mut expected = 0.0;
        for (&(price, weight), &[charge, discharge]) in prices.iter().zip(limits) {
            let lo = -charge.min((capacity - energy) / (ETA_CHARGE * DELTA_T)).max(0.0);
            let hi = discharge.min(energy * ETA_DISCHARGE / DELTA_T).max(0.0);
            let mut best = next[i];
            for action in [lo, 0.67 * lo, 0.33 * lo, 0.33 * hi, 0.67 * hi, hi] {
                let rate = if action < 0.0 { ETA_CHARGE } else { 1.0 / ETA_DISCHARGE };
                let next_pos = (energy - action * DELTA_T * rate) / step;
                let profit = (action * price - action.abs() * KAPPA_TX) * DELTA_T;
                best = best.max(profit + queue_interpolate(next, next_pos));
            }
            expected += weight * best;
        }
        *value = expected;
    }
}

impl SharedQueues {
    fn build(
        challenge: &Challenge,
        sens: &[Vec<f64>],
        hp: &Hyperparameters,
        flow_cache: Option<&Mutex<ExogenousFlowCache>>,
        pilot_actions: &Option<Vec<Vec<[f64; 2]>>>,
        paired_prices: Option<&[Vec<[f64; 2]>]>,
        derates: &[Vec<[f64; 2]>],
        premiums: &[Vec<f64>],
    ) -> Option<Self> {
        let actions = pilot_actions.as_deref()?;
        let end = challenge.num_steps;
        let start = hp.search_queue_start;
        if start >= end.saturating_sub(1) || derates.len() != challenge.num_batteries {
            return None;
        }
        let batteries = &challenge.batteries;
        let flows: Vec<_> = (0..end).map(|t| {
            cached_exogenous_flows(challenge, t, &challenge.exogenous_injections[t], flow_cache)
        }).collect();
        let limits = &challenge.network.flow_limits;
        let mut ranked = Vec::new();
        for (l, row) in sens.iter().enumerate() {
            if limits[l] <= 1e-6 {
                continue;
            }
            for sign in [-1.0, 1.0] {
                let peak = row.iter().map(|s| s * sign).fold(0.0f64, f64::max);
                if peak <= 1e-6 {
                    continue;
                }
                let members: Vec<_> = row.iter().enumerate().filter_map(|(b, s)| {
                    let w = s * sign / peak;
                    (w >= 0.16).then_some((b, w))
                }).collect();
                if members.len() < 3 {
                    continue;
                }
                let reach: f64 = members.iter()
                    .map(|&(b, w)| w * batteries[b].power_discharge_mw * peak)
                    .sum();
                let stress: f64 = flows[start..].iter().map(|f| {
                    (0.65 * reach - (limits[l] - (sign * f[l]).abs()).max(0.0)).max(0.0)
                }).sum();
                if stress > 1e-6 {
                    ranked.push((stress / (1.0 + reach), l, sign, peak, members));
                }
            }
        }
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        ranked.truncate(hp.search_queue_groups * 3);
        let market = &challenge.market.params;
        let standard = market.volatility * 0.85;
        let jump = market.jump_probability.clamp(0.0, 1.0);
        let normal = 1.0 - jump;
        let alpha = market.tail_index.max(1.01);
        let jump_mean = alpha / (alpha - 1.0);
        let high_mean = jump_mean * 0.12f64.powf(-1.0 / alpha);
        let low_mean = (jump_mean - 0.12 * high_mean) / 0.88;
        let cases = [
            (1.0 - 1.7320508075688772 * standard, normal / 6.0),
            (1.0, normal * (2.0 / 3.0)),
            (1.0 + 1.7320508075688772 * standard, normal / 6.0),
            (1.0 + low_mean, 0.88 * jump),
            (1.0 + high_mean, 0.12 * jump),
        ];
        let mut assigned = [false; 100];
        let mut regions = Vec::new();
        for (_, line, sign, peak, members) in ranked {
            if regions.len() == hp.search_queue_groups {
                break;
            }
            if members.iter().filter(|&&(b, _)| !assigned[b]).count() < 3 {
                continue;
            }
            let mut present = [false; 100];
            let mut storage = 0.0;
            for &(b, weight) in &members {
                present[b] = true;
                storage += weight * (batteries[b].soc_max_mwh - batteries[b].soc_min_mwh);
            }
            let step = storage / (QUEUE_LEVELS - 1) as f64;
            if !step.is_finite() || step <= 1e-6 {
                continue;
            }
            let mut constrained_energy = 0.0;
            let mut stages = Vec::with_capacity(end - start);
            for t in start..end {
                let mut capacity = [0.0f64; 2];
                let (mut priced, mut premium, mut quote_weight) = (0.0f64, 0.0f64, 0.0f64);
                let mut path_price = [0.0; 2];
                for &(b, weight) in &members {
                    let battery = &batteries[b];
                    let node = battery.node;
                    capacity[0] += weight * battery.power_charge_mw * derates[b][t][0];
                    capacity[1] += weight * battery.power_discharge_mw * derates[b][t][1];
                    let w = weight * battery.power_discharge_mw;
                    priced += w * challenge.market.day_ahead_prices[t][node];
                    premium += w * premiums[t][b];
                    quote_weight += w;
                    if let Some(paired) = paired_prices {
                        path_price[0] += w * paired[t][node][0];
                        path_price[1] += w * paired[t][node][1];
                    }
                }
                let mut outside = [0.0; 2];
                for b in 0..batteries.len() {
                    if !present[b] {
                        let a = sign * sens[line][b];
                        outside[0] += a * actions[t][b][0];
                        outside[1] += a * actions[t][b][1];
                    }
                }
                let mean = 0.5 * (outside[0] + outside[1]);
                let cheap = usize::from(path_price[1] < path_price[0]);
                let prices = cases.map(|(factor, weight)| {
                    ((factor * priced + premium) / quote_weight.max(1e-9), weight)
                });
                let mut caps = [capacity; QUEUE_PRICE_CASES];
                for (k, cap) in caps.iter_mut().enumerate() {
                    let occupancy = if hp.search_queue_mode == 2 && paired_prices.is_some() && k != 1 {
                        let path = if k == 0 { cheap } else { 1 - cheap };
                        0.65 * outside[path] + 0.35 * mean
                    } else {
                        mean
                    };
                    let flow = sign * flows[t][line] + occupancy;
                    cap[0] = cap[0].min((limits[line] + flow).max(0.0) / peak);
                    cap[1] = cap[1].min((limits[line] - flow).max(0.0) / peak);
                    constrained_energy += prices[k].1 * (capacity[0] + capacity[1] - cap[0] - cap[1]) * DELTA_T;
                }
                stages.push((prices, capacity, caps));
            }
            if constrained_energy < 0.03 * storage {
                continue;
            }
            let mut reference = [0.0; QUEUE_LEVELS];
            let mut network = [0.0; QUEUE_LEVELS];
            let mut adjustment = vec![[0.0; QUEUE_LEVELS]; end + 1];
            for (offset, (prices, capacity, caps)) in stages.into_iter().enumerate().rev() {
                let mut next_reference = [0.0; QUEUE_LEVELS];
                let mut next_network = [0.0; QUEUE_LEVELS];
                queue_backup(&mut next_reference, &reference, step, &prices, &[capacity; QUEUE_PRICE_CASES]);
                queue_backup(&mut next_network, &network, step, &prices, &caps);
                reference = next_reference;
                network = next_network;
                for i in 0..QUEUE_LEVELS {
                    adjustment[start + offset][i] = network[i] - reference[i];
                }
            }
            for &(b, _) in &members {
                assigned[b] = true;
            }
            regions.push(CorridorQueue { members, energy_per_knot: step, adjustment });
        }
        (!regions.is_empty()).then_some(Self { start, strength: hp.search_queue_strength, regions })
    }

    fn bids(&self, challenge: &Challenge, state: &State) -> Option<[Option<QueueBid<'_>>; 100]> {
        let t = state.time_step;
        if t < self.start || t + 1 >= challenge.num_steps {
            return None;
        }
        let mut bids = [None; 100];
        for region in &self.regions {
            let energy: f64 = region.members.iter().map(|&(b, weight)| {
                weight * (state.socs[b] - challenge.batteries[b].soc_min_mwh)
            }).sum();
            for &(b, participation) in &region.members {
                if bids[b].is_none() {
                    let node = challenge.batteries[b].node;
                    let price = challenge.market.day_ahead_prices[t][node].clamp(12.0, 150.0);
                    bids[b] = Some(QueueBid {
                        values: &region.adjustment[t + 1],
                        energy,
                        per_knot: region.energy_per_knot,
                        participation,
                        strength: self.strength,
                        limit: 0.32 * price,
                    });
                }
            }
        }
        Some(bids)
    }
}

struct ExportRegion {
    members: Vec<(usize, f64)>,
    peak_sensitivity: f64,
    energy_scale: f64,
    remaining: Vec<[f64; 2]>,
}


// Continuation value of a limited number of discharge opportunities, with zero
// terminal salvage. Each lot is one full-power interval of deliverable energy.
struct TerminalSale {
    start: usize,
    n: usize,
    width: usize,
    marginal: Vec<f64>,
}

impl TerminalSale {
    fn build(c: &Challenge, premiums: &[Vec<f64>], mode: usize) -> Option<Self> {
        if mode == 0 || !capstone_problem(c) { return None; }
        let start = c.num_steps.saturating_sub(84);
        let width = 10;
        let n = c.batteries.len();
        let end = c.num_steps;
        let mut marginal = vec![0.0; (end - start + 1) * n * width];
        let jump = c.market.params.jump_probability;
        let alpha = c.market.params.tail_index;
        let normal = [(-1.7320508075688772, 1.0/6.0), (0.0, 2.0/3.0), (1.7320508075688772, 1.0/6.0)];
        // Each Pareto bin uses its conditional mean, including the unbounded last bin.
        let tail_cuts: [f64; 5] = [0.0, 0.5, 0.85, 0.98, 1.0];
        let mut pareto = [(0.0, 0.0); 4];
        for (i, ab) in tail_cuts.windows(2).enumerate() {
            let p = ab[1] - ab[0];
            let beta = 1.0 - 1.0 / alpha;
            pareto[i] = (((1.0-ab[0]).powf(beta) - (1.0-ab[1]).powf(beta)) / (beta*p), p);
        }
        for t in (start..end).rev() {
            for (b, battery) in c.batteries.iter().enumerate() {
                let i = ((t-start)*n+b)*width;
                let da = c.market.day_ahead_prices[t][battery.node];
                let mut atoms = [(0.0, 0.0); 15];
                for (j, &(z, prob)) in normal.iter().enumerate() {
                    let base = da*(1.0+constants::MU_BIAS+c.market.params.volatility*z)+premiums[t][b];
                    let sale = |p:f64| battery.efficiency_discharge*(p.clamp(constants::LAMBDA_MIN,constants::LAMBDA_MAX)-KAPPA_TX);
                    atoms[5*j]=(sale(base),prob*(1.0-jump));
                    for (k,&(x,p)) in pareto.iter().enumerate() {
                        atoms[5*j+k+1]=(sale(base+da*x),prob*jump*p);
                    }
                }
                let mut prev_call = 0.0;
                for k in 0..width {
                    let next=marginal[i+n*width+k];
                    let call=atoms.iter().map(|&(value,p)|p*(value-next).max(0.0)).sum::<f64>();
                    marginal[i+k] = (next+call-prev_call).max(0.0);
                    prev_call=call;
                }
            }
        }
        Some(Self {start, n, width, marginal})
    }

    fn adjust(&self, c:&Challenge, s:&State, dps:&[BatteryDP], mode:usize, adjustments:&mut [f64;100]) {
        let t=s.time_step;
        if t < self.start || t+1>=c.num_steps {return}
        let ramp=((t-self.start) as f64 / 12.0).min(1.0);
        for (b,bat) in c.batteries.iter().enumerate() {
            let unit=bat.power_discharge_mw*DELTA_T/bat.efficiency_discharge;
            let lots=(s.socs[b]-bat.soc_min_mwh)/unit.max(1e-8);
            if lots>=self.width as f64 {continue}
            let k=(lots-0.5).clamp(0.0,(self.width-1) as f64);
            let j=k as usize;let f=k-j as f64;
            let idx=((t+1-self.start)*self.n+b)*self.width;
            let target=self.marginal[idx+j]*(1.0-f)+self.marginal[idx+(j+1).min(self.width-1)]*f;
            let existing=dv_dsoc(&dps[b],t,s.socs[b])-adjustments[b];
            let current=c.market.day_ahead_prices[t][bat.node];
            let (weight, cap)=if mode==1 {(0.33,0.25)} else {(0.70,0.50)};
            // The sell-only portfolio value supplies a floor. Preserve the
            // original arbitrage curve when it already values this unit more.
            adjustments[b]-=ramp*weight*(target-existing).max(0.0).min(cap*current.max(1.0));
        }
    }
}

fn relative_sale_priority(c:&Challenge, s:&State, mode:usize, bids:&mut [f64;100]) {
    let n=c.batteries.len();
    let day=&c.market.day_ahead_prices[s.time_step];
    let mut spreads=[0.0;100];
    for (b,battery) in c.batteries.iter().enumerate() {
        spreads[b]=s.rt_prices[battery.node]-day[battery.node];
    }
    let mut sorted=spreads;
    let (_,center,_)=sorted[..n].select_nth_unstable_by(n/2,f64::total_cmp);
    let center=*center;
    let remaining=c.num_steps-s.time_step;
    if remaining<2 {return}
    let late=((s.time_step as f64-110.0)/34.0).clamp(0.0,1.0);
    for (b,bat) in c.batteries.iter().enumerate() {
        let scale=(day[bat.node].abs()*c.market.params.volatility).max(3.0);
        let surprise=spreads[b]-center;
        let lots=(s.socs[b]-bat.soc_min_mwh)/(bat.power_discharge_mw*DELTA_T/bat.efficiency_discharge).max(1e-8);
        let scarcity=1.0/(1.0+0.25*lots);
        let pressure=match mode {
            1=>(surprise-0.5*scale).max(0.0).min(3.0*scale)*0.30,
            2=>0.25*surprise.clamp(-2.0*scale,3.0*scale),
            // Preserve the last deliverable lot at ordinary nodes; release it
            // when the live node actually pays for the scarcity.
            3=>0.30*(surprise-0.6*scale).clamp(-2.0*scale,3.0*scale)*(0.25+0.75*scarcity),
            _=>0.50*(surprise-scale).clamp(-scale,3.0*scale),
        };
        bids[b]+=late*pressure;
    }
}


// A local continuation mark trained on certified trajectories with a jointly
// dispatched, finite look-ahead label. The quote model sees public data only.
const TEACH_FEATURES: usize = 27;

const TEACH_QUOTE: [f64; TEACH_FEATURES] = [
    49.339299446265, 43.630901118469, -2.224197530641, 9.496721827394, 21.127795306525, 12.700777549633,
    15.713972145866, -1.989616499044, 3.074549949353, 1.504797846548, -25.063925910394, -12.348555508076,
    0.590022858003, 0.000000000000, 0.000000000000, 0.000156632705, 0.000164464333, -0.386204362950,
    0.433638149926, 1.945742095917, -13.465809851607, 0.000000000000, 19.741800089668, 0.782918421059,
    2.632605662236, 3.032236554286, 0.347900705947,
];
const TEACH_STOCK: [f64; TEACH_FEATURES] = [
    0.355882261390, 0.023941500319, 0.279212817291, 0.090543521730, 0.008555138780, -0.042246972267,
    0.006720126019, -0.008511324913, 0.038484040472, 0.000000000000, 0.000000000000, 0.000000000000,
    0.000000000000, 0.000000000000, 0.000000000000, 0.000000542297, 0.000000569412, -0.123523405005,
    0.000000000000, 0.000000000000, 0.000000000000, 0.000000000000, 0.067603387288, -0.018920131799,
    0.000000000000, 0.000000000000, 0.000000000000,
];


fn teach_dot(x: &[f64; TEACH_FEATURES], w: &[f64; TEACH_FEATURES]) -> f64 {
    x.iter().zip(w).map(|(a, b)| a * b).sum()
}

fn teach66_adjust(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    mode: usize,
    existing: Option<&[f64; 100]>,
) -> Option<[f64; 100]> {
    let t = state.time_step;
    if !(96..144).contains(&t) || !(1..=5).contains(&mode) || !capstone_problem(challenge) {
        return None;
    }
    let mut overall = 0.0f64;
    let mut market = 0.0f64;
    let da = &challenge.market.day_ahead_prices[t];
    for (battery, &stock) in challenge.batteries.iter().zip(&state.socs) {
        let span = (battery.soc_max_mwh - battery.soc_min_mwh).max(1e-8);
        overall += ((stock - battery.soc_min_mwh) / span).clamp(0.0, 1.0);
        market += state.rt_prices[battery.node] - da[battery.node];
    }
    let center = market / challenge.num_batteries as f64;
    let fleet = overall / challenge.num_batteries as f64 - 0.45;
    let phase = (t as f64 - 120.0) / 24.0;
    let fade = ((t - 95).min(144 - t) as f64 / 6.0).min(1.0);
    let mut output = [0.0; 100];
    let mut mean_power = 0.0;
    let mut weighted = 0.0;
    for (b, value) in output.iter_mut().enumerate().take(challenge.num_batteries) {
        let basis = super::expert_value::features(challenge, state, b, center);
        let mut row = [0.0; TEACH_FEATURES];
        row[..23].copy_from_slice(&basis[..23]);
        row[23] = phase;
        row[24] = fleet;
        row[25] = basis[9] * fleet;
        row[26] = phase * basis[9];
        let opportunity = teach_dot(&row, &TEACH_QUOTE).clamp(0.0, 160.0);
        let next_mark = (dv_dsoc(&dps[b], t, state.socs[b]) - existing.map_or(0.0, |x| x[b])).max(0.0);
        let reference = da[challenge.batteries[b].node].clamp(15.0, 130.0);
        let gap = (opportunity - next_mark).clamp(-0.27 * reference, 0.27 * reference);
        let aim = teach_dot(&row, &TEACH_STOCK).clamp(0.02, 0.95);
        let stock_gap = aim - (basis[9] + 0.5);
        let increment = match mode {
            1 => 0.20 * gap,
            2 => {
                let agreement = (stock_gap * gap.signum() / 0.15).clamp(0.0, 1.0);
                0.36 * gap * agreement
            }
            3 => 0.28 * gap,
            4 => {
                let battery = &challenge.batteries[b];
                let sell_now = battery.efficiency_discharge * (state.rt_prices[battery.node] - KAPPA_TX);
                let patience = ((opportunity + 4.0 - sell_now) / 12.0).clamp(0.0, 1.0);
                (18.0 * (stock_gap - 0.035)).clamp(0.0, 2.5) * patience
            }
            _ => {
                let power = challenge.batteries[b].power_charge_mw
                    .max(challenge.batteries[b].power_discharge_mw);
                let local = gap.clamp(-14.0, 14.0);
                mean_power += power;
                weighted += local * power;
                local
            }
        };
        // The caller subtracts a discount from the value of the next unit held.
        *value = -fade * increment;
    }
    if mode == 5 {
        let offset = fade * weighted / mean_power.max(1e-8);
        for v in &mut output {
            *v = 0.18 * (*v + offset);
        }
    }
    Some(output)
}


struct TerminalRegions {
    start: usize,
    strength: f64,
    regions: Vec<ExportRegion>,
}

impl TerminalRegions {
    fn build(
        challenge: &Challenge,
        dps: &[BatteryDP],
        sens: &[Vec<f64>],
        hp: &Hyperparameters,
        flow_cache: Option<&Mutex<ExogenousFlowCache>>,
    ) -> Option<Self> {
        let start = hp.search_terminal_region_start;
        let end = challenge.num_steps;
        if hp.search_terminal_region == 0 || hp.search_terminal_region_strength == 0.0
            || !capstone_problem(challenge) || start >= end.saturating_sub(1)
        {
            return None;
        }
        let batteries = &challenge.batteries;
        let exogenous: Vec<Vec<f64>> = (start..end)
            .map(|t| cached_exogenous_flows(challenge, t, &challenge.exogenous_injections[t], flow_cache))
            .collect();
        let market = &challenge.market;
        let sale_power: Vec<Vec<f64>> = if hp.search_terminal_region == 2 {
            (start..end).map(|t| {
                batteries.iter().zip(dps).map(|(battery, dp)| {
                    // Match the standalone overflow-free sale threshold at
                    // typical available stock, then estimate its offerable MW.
                    let mid = battery.soc_min_mwh
                        + 0.60 * (battery.soc_max_mwh - battery.soc_min_mwh);
                    let strike = dv_dsoc(dp, t, mid).max(0.0)
                        / battery.efficiency_discharge + KAPPA_TX;
                    let da = market.day_ahead_prices[t][battery.node];
                    let spread = market.params.volatility * da.max(0.0) + 4.0;
                    let z = (strike - da) / spread;
                    let normal = 0.5 - 0.5 * z / (z * z + 1.5).sqrt();
                    let tail = (strike / da.max(1.0) - 1.0).max(1.0)
                        .powf(-market.params.tail_index);
                    let jump = market.params.jump_probability.clamp(0.0, 1.0);
                    battery.power_discharge_mw * ((1.0 - jump) * normal + jump * tail)
                }).collect()
            }).collect()
        } else {
            Vec::new()
        };
        let limits = &challenge.network.flow_limits;
        let mut shortlist = Vec::new();
        for (line, row) in sens.iter().enumerate() {
            let limit = limits[line];
            if limit <= 1e-6 || !limit.is_finite() {
                continue;
            }
            for sign in [-1.0f64, 1.0] {
                let peak = row.iter().map(|a| sign * a).fold(0.0f64, f64::max);
                let cutoff = (0.08 * peak).max(1e-6);
                let members: Vec<_> = row.iter().enumerate().filter_map(|(b, a)| {
                    let impact = sign * a;
                    (impact >= cutoff).then_some((b, impact))
                }).collect();
                if members.len() < 3 {
                    continue;
                }
                let reach: f64 = members.iter()
                    .map(|&(b, impact)| impact * batteries[b].power_discharge_mw).sum();
                let pressure: f64 = exogenous.iter()
                    .map(|flow| (reach - (limit - sign * flow[line]).max(0.0)).max(0.0))
                    .sum();
                if pressure > 1e-6 {
                    shortlist.push((pressure / (1.0 + reach), line, sign, members, peak, reach));
                }
            }
        }
        shortlist.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        shortlist.truncate(16);
        let mut regions = Vec::new();
        for (_, line, sign, members, peak_sensitivity, reach) in shortlist {
            let opposing: Vec<_> = sens[line].iter().enumerate().filter_map(|(b, a)| {
                let relief = -sign * a;
                (relief > 1e-8).then_some((b, relief))
            }).collect();
            let full_relief: f64 = opposing.iter()
                .map(|&(b, relief)| relief * batteries[b].power_discharge_mw).sum();
            let energy_scale: f64 = members.iter().map(|&(b, impact)| {
                let battery = &batteries[b];
                impact * (battery.soc_max_mwh - battery.soc_min_mwh) * battery.efficiency_discharge
            }).sum();
            let mut remaining = vec![[0.0; 2]; end - start + 1];
            for offset in (0..end - start).rev() {
                let room = (limits[line] - sign * exogenous[offset][line]).max(0.0);
                let (independent, relief) = if let Some(sales) = sale_power.get(offset) {
                    (
                        members.iter().map(|&(b, impact)| impact * sales[b]).sum(),
                        opposing.iter().map(|&(b, gain)| gain * sales[b]).sum(),
                    )
                } else {
                    (reach, full_relief)
                };
                let joint = independent.min(room + relief);
                remaining[offset] = [
                    remaining[offset + 1][0] + joint * DELTA_T,
                    remaining[offset + 1][1] + (independent - joint) * DELTA_T,
                ];
            }
            if remaining[0][1] > 0.01 * energy_scale {
                regions.push(ExportRegion { members, peak_sensitivity, energy_scale, remaining });
            }
        }
        (!regions.is_empty()).then_some(Self { start, strength: hp.search_terminal_region_strength, regions })
    }

    fn discount(&self, challenge: &Challenge, state: &State) -> Option<[f64; 100]> {
        let t = state.time_step;
        let offset = t.checked_sub(self.start)? + 1;
        let steps_left = challenge.num_steps.saturating_sub(t + 1);
        if steps_left == 0 {
            return None;
        }
        let mut discount = [0.0f64; 100];
        let fade = (steps_left as f64 / 6.0).min(1.0);
        let mut active = false;
        for region in &self.regions {
            let [future_delivery, congestion_loss] = region.remaining[offset];
            let stock: f64 = region.members.iter().map(|&(b, impact)| {
                let battery = &challenge.batteries[b];
                impact * (state.socs[b] - battery.soc_min_mwh).max(0.0) * battery.efficiency_discharge
            }).sum();
            // Only discount inventory that can strand because of the shared
            // line. Price scarcity by itself or a low individual SOC never
            // creates a correction.
            let excess = (stock - future_delivery - 0.03 * region.energy_scale).max(0.0)
                .min(congestion_loss);
            let burden = (excess / (0.26 * region.energy_scale).max(1e-6)).min(1.0);
            if burden <= 1e-8 {
                continue;
            }
            let fraction = (0.24 * self.strength * fade * burden).min(0.28);
            for &(b, impact) in &region.members {
                let node = challenge.batteries[b].node;
                let scale = challenge.market.day_ahead_prices[t][node].clamp(12.0, 150.0);
                let concession = scale * fraction * (impact / region.peak_sensitivity);
                discount[b] = discount[b].max(concession);
                active = true;
            }
        }
        active.then_some(discount)
    }
}

fn screen_step_lines(
    challenge: &Challenge,
    state: &State,
    sens: &[Vec<f64>],
    base: &[f64],
    margin: f64,
    cache: &Mutex<ExogenousFlowCache>,
) -> Option<Vec<bool>> {
    if !margin.is_finite() || margin < 0.0
        || state.action_bounds.iter().zip(&challenge.batteries).any(|(&(lo, hi), b)| {
            !lo.is_finite() || !hi.is_finite()
                || lo < -b.power_charge_mw || hi > b.power_discharge_mw
        })
    {
        return None;
    }
    let cache = cache.lock().unwrap();
    let reach = cache.nominal_reach.get_or_init(|| {
        sens.iter().map(|row| row.iter().zip(&challenge.batteries)
            .map(|(&a, b)| a.abs() * b.power_charge_mw.max(b.power_discharge_mw))
            .sum::<f64>()).collect()
    });
    Some(reach.iter().zip(base).zip(&challenge.network.flow_limits)
        .map(|((&reach, &flow), &limit)| {
            let envelope = flow.abs() + reach;
            envelope.is_finite()
                && envelope + margin + 1e-6 * (1.0 + envelope) < limit
        }).collect())
}

fn direct_live_dispatch(
    challenge: &Challenge,
    state: &State,
    sens: &[Vec<f64>],
    profit: &[f64],
    upper: &[f64],
    owner: &[usize],
    direction: &[f64],
    screened: &[bool],
    bound: impl Fn(usize, bool) -> f64,
    epoch: u32,
) -> Option<Vec<f64>> {
    let mut action = vec![0.0; challenge.num_batteries];
    for j in 0..profit.len() {
        if profit[j] > 0.0 {
            action[owner[j]] += direction[j] * upper[j];
        }
    }
    let mut selected = None;
    let mut largest = 1e-8;
    let relevant = |line: usize| {
        screened.get(line) != Some(&true) && challenge.network.flow_limits[line] > 1e-6
    };
    for (line, row) in sens.iter().enumerate() {
        if relevant(line) {
            let flow = dot_seq(row, &action);
            let up = flow >= 0.0;
            let excess = flow.abs() - bound(line, up);
            if excess > largest {
                largest = excess;
                selected = Some((line, up));
            }
        }
    }
    if let Some((line, up)) = selected {
        let sign = if up { 1.0 } else { -1.0 };
        let row = &sens[line];
        let mut bids = Vec::new();
        for j in 0..profit.len() {
            let movement = if profit[j] > 0.0 { -direction[j] } else { direction[j] };
            let relief = -movement * sign * row[owner[j]];
            if relief > 1e-12 && upper[j] > 0.0 {
                bids.push((profit[j].abs() / relief, j, movement, relief));
            }
        }
        bids.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, j, movement, relief) in bids {
            let volume = (largest / relief).min(upper[j]);
            action[owner[j]] += movement * volume;
            largest -= volume * relief;
            if largest <= 1e-9 {
                break;
            }
        }
        if largest > 1e-8 {
            return None;
        }
        // A feasible optimum of a one-line relaxation is also an optimum of
        // the complete LP. If a different row still binds, use simplex.
        for (line, row) in sens.iter().enumerate() {
            if relevant(line) {
                let flow = dot_seq(row, &action);
                if flow.abs() > bound(line, flow >= 0.0) + 1e-8 {
                    return None;
                }
            }
        }
    }
    clamp_to_bounds(&mut action, &state.action_bounds);
    if !is_flow_feasible(challenge, state, &action) {
        return None;
    }
    if let Some((line, up)) = selected {
        let mut hot = hot_lines().lock().unwrap();
        if hot.len() < 2 * sens.len() {
            hot.resize(2 * sens.len(), 0);
        }
        hot[line * 2 + up as usize] = epoch;
    }
    Some(action)
}

fn solve_step_lp(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    hp: &Hyperparameters,
    mut prem_out: Option<&mut Vec<[f64; 3]>>,
    flow_cache: Option<&Mutex<ExogenousFlowCache>>,
    terminal_discount: Option<&[f64]>,
    queue_bids: Option<&[Option<QueueBid<'_>>]>,
    mut row_shadow: Option<&mut Vec<pilot_fleet::LineShadow>>,
) -> Option<Vec<f64>> {
    let num_b = challenge.num_batteries;
    let t = state.time_step;
    let n_lines = sens.len();
    // Only the executed dispatch uses the finer inventory approximation.
    // Pilot columns retain their existing segmentation and dual accounting.
    let refined_dispatch = prem_out.is_none() && capstone_dispatch_refinement(challenge, hp);
    let kk = if refined_dispatch {
        hp.search_dispatch_segments.unwrap_or(2).clamp(1, 8)
    } else {
        hp.step_seg_k.max(1)
    };
    let single_segment_columns = kk == 1 && capstone_pilot_path(challenge, hp);
    let compact_basic_slacks = (single_segment_columns || refined_dispatch) && hp.step_dual != 0;
    let remaining = challenge.num_steps - (t + 1);
    let terminal_bids = refined_dispatch && hp.step_seg_k > 1 && kk == 2 && remaining > 0;
    let split_bids = terminal_bids && super::effort::VARIANT.with(|v| v.get() == 2);
    let zero = vec![0.0f64; num_b];
    let injections = challenge.compute_total_injections(state, &zero);
    let base = cached_exogenous_flows(challenge, t, &injections, flow_cache);
    let margin = hp.blk_flow_margin;
    let limits = &challenge.network.flow_limits;
    let screened_lines = if hp.search_screen_lines {
        flow_cache.and_then(|cache| screen_step_lines(challenge, state, sens, &base, margin, cache))
    } else {
        None
    };
    let screened_lines = screened_lines.as_deref().unwrap_or(&[]);
    let local_bounds = if compact_basic_slacks {
        match flow_cache {
            Some(cache) => {
                let cache = cache.lock().unwrap();
                certify_local_bounds(
                    challenge, state, sens, &base, margin, &cache.local_bridges,
                )
            }
            None => None,
        }
    } else {
        None
    };
    let action_bounds = local_bounds.as_ref().map_or(
        state.action_bounds.as_slice(), |local| local.bounds.as_slice(),
    );
    let calibrate_curve=refined_dispatch && t+1<challenge.num_steps && hp.reservation_curve87.iter().any(|&b|b!=0.);
    let columns = 2 * kk.min(8) * num_b;
    let mut col_b = Vec::with_capacity(columns);
    let mut col_sign = Vec::with_capacity(columns);
    let mut c_obj = Vec::with_capacity(columns);
    let mut hi = Vec::with_capacity(columns);
    for b in 0..num_b {
        let battery = &challenge.batteries[b];
        let soc0 = state.socs[b];
        let price = state.rt_prices[battery.node];
        let discount = terminal_discount.map_or(0.0, |d| d[b]);
        let queue = queue_bids.and_then(|bids| bids[b]);
        let stop = if refined_dispatch && t+1 < challenge.num_steps && hp.search_stop_segments > 0.0 {
            let span=battery.soc_max_mwh-battery.soc_min_mwh;
            let low=battery.soc_min_mwh;
            Some(StoredCash {
                curve:super::expert_value::segment_stop_curve(challenge,state,b), low,span,
                initial_value:dp_eval_future(&dps[b],t+1,soc0),
                weight:hp.search_stop_segments.clamp(0.0,1.0),
            })
        } else {None};
        let bid = (queue.is_some() || stop.is_some()).then_some(PortfolioBid{queue,stop});
        let (anchor,level,spread)=if calibrate_curve{
            let neutral=dv_dsoc(&dps[b],t,0.5*(battery.soc_min_mwh+battery.soc_max_mwh));
            super::economic_curve(challenge,t,battery.node,dv_dsoc(&dps[b],t,soc0),neutral,&hp.reservation_curve87)
        }else{(0.,0.,0.)};
        let marginal = |value:f64,charge:bool| {
            let adjust=if calibrate_curve{level+hp.reservation_curve87[2]*(value-anchor)+if charge{spread}else{-spread}}else{0.};
            let value=if adjust!=0.{value+adjust}else{value};let value=if discount!=0.{value-discount}else{value};value.max(0.)
        };
        let (u_min, u_max) = action_bounds[b];
        let c_hi = (-u_min).max(0.0);
        let d_hi = u_max.max(0.0);
        let e_lo = (soc0 - (DELTA_T / ETA_DISCHARGE) * d_hi).max(battery.soc_min_mwh);
        let e_hi = (soc0 + ETA_CHARGE * DELTA_T * c_hi).min(battery.soc_max_mwh);
        if single_segment_columns {
            if e_hi <= e_lo + 1e-12 {
                continue;
            }
            let cap = kk;
            let k = 1usize;
            let mut pts = [(0.0f64, 0.0f64); 3];
            let mut point_count = 0usize;
            for sample in 0..3usize {
                let x = match sample {
                    0 => soc0 - (soc0 - e_lo) * (k as f64) / (cap as f64),
                    1 => soc0,
                    _ => soc0 + (e_hi - soc0) * (k as f64) / (cap as f64),
                };
                if point_count > 0 && x <= pts[point_count - 1].0 + 1e-12 {
                    continue;
                }
                pts[point_count] = (x, queue_term_value(&dps[b], t + 1, x, soc0, bid));
                point_count += 1;
            }
            if point_count < 2 {
                continue;
            }
            if point_count == 3 {
                let s1 = (pts[1].1 - pts[0].1) / (pts[1].0 - pts[0].0);
                let s2 = (pts[2].1 - pts[1].1) / (pts[2].0 - pts[1].0);
                if s2 >= s1 - 1e-12 {
                    pts[1] = pts[2];
                    point_count = 2;
                }
            }
            let (mut up_w, mut up_s, mut dn_w, mut dn_s) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for j in 1..point_count {
                let (xa, va) = pts[j - 1];
                let (xb, vb) = pts[j];
                let slope = (vb - va) / (xb - xa);
                let lo_part = xa.max(e_lo);
                let hi_part = xb.min(e_hi);
                if hi_part <= lo_part + 1e-12 {
                    continue;
                }
                let d_lo = lo_part.min(soc0);
                let d_hi = hi_part.min(soc0);
                if d_hi > d_lo + 1e-12 {
                    dn_w = d_hi - d_lo;
                    dn_s = slope;
                }
                let u_lo = lo_part.max(soc0);
                let u_hi = hi_part.max(soc0);
                if u_hi > u_lo + 1e-12 && up_w == 0.0 {
                    up_w = u_hi - u_lo;
                    up_s = slope;
                }
            }
            if up_w > 0.0 {
                let wdt = (up_w / (ETA_CHARGE * DELTA_T)).min(c_hi - 0.0);
                if wdt > 1e-12 {
                    col_b.push(b);
                    col_sign.push(-1.0);
                    hi.push(wdt);
                    c_obj.push(-(price + KAPPA_TX) * DELTA_T + marginal(up_s,true) * ETA_CHARGE * DELTA_T);
                }
            }
            if dn_w > 0.0 {
                let wdt = (dn_w * ETA_DISCHARGE / DELTA_T).min(d_hi - 0.0);
                if wdt > 1e-12 {
                    col_b.push(b);
                    col_sign.push(1.0);
                    hi.push(wdt);
                    c_obj.push((price - KAPPA_TX) * DELTA_T - marginal(dn_s,false) * (DELTA_T / ETA_DISCHARGE));
                }
            }
            continue;
        }
        let (inline, allocated);
        let (up_w, up_s, dn_w, dn_s) = if hp.search_term_stack && kk <= INLINE_TERM_SEGMENTS {
            let sale_ceiling = if terminal_bids && bid.is_none() {
                let ceiling = battery.soc_min_mwh + remaining as f64 * DELTA_T
                    * battery.power_discharge_mw / battery.efficiency_discharge;
                (e_lo < ceiling && ceiling < e_hi).then_some(ceiling)
            } else {
                None
            };
            inline = build_inline_term_value(
                &dps[b], t + 1, soc0, e_lo, e_hi, kk, bid, sale_ceiling, split_bids,
            );
            (&inline.up_w[..kk], &inline.up_s[..kk], &inline.dn_w[..kk], &inline.dn_s[..kk])
        } else {
            allocated = build_term_value(&dps[b], t + 1, soc0, e_lo, e_hi, kk, bid);
            (&allocated.up_w[..], &allocated.up_s[..], &allocated.dn_w[..], &allocated.dn_s[..])
        };
        let mut used_c = 0.0f64;
        for k in 0..kk {
            if up_w[k] <= 0.0 {
                continue;
            }
            let wdt = (up_w[k] / (ETA_CHARGE * DELTA_T)).min(c_hi - used_c);
            if wdt <= 1e-12 {
                continue;
            }
            used_c += wdt;
            col_b.push(b);
            col_sign.push(-1.0);
            hi.push(wdt);
            c_obj.push(-(price + KAPPA_TX) * DELTA_T + marginal(up_s[k],true) * ETA_CHARGE * DELTA_T);
        }
        let mut used_d = 0.0f64;
        for k in 0..kk {
            if dn_w[k] <= 0.0 {
                continue;
            }
            let wdt = (dn_w[k] * ETA_DISCHARGE / DELTA_T).min(d_hi - used_d);
            if wdt <= 1e-12 {
                continue;
            }
            used_d += wdt;
            col_b.push(b);
            col_sign.push(1.0);
            hi.push(wdt);
            c_obj.push((price - KAPPA_TX) * DELTA_T - marginal(dn_s[k],false) * (DELTA_T / ETA_DISCHARGE));
        }
    }
    let n_vars = c_obj.len();
    let lo = vec![0.0f64; n_vars];
    let bound_of = |l: usize, up: bool| -> f64 {
        if up {
            (limits[l] - base[l] - margin).max(0.0)
        } else {
            (limits[l] + base[l] - margin).max(0.0)
        }
    };
    let epoch: u32 = {
        let mut e = hot_epoch().lock().unwrap();
        *e = e.saturating_add(1);
        *e
    };
    if hp.search_direct_live_lp && prem_out.is_none() {
        if let Some(action) = direct_live_dispatch(
            challenge, state, sens, &c_obj, &hi, &col_b, &col_sign,
            screened_lines, &bound_of, epoch,
        ) {
            return Some(action);
        }
    }
    let mut in_active = vec![false; 2 * n_lines];
    let mut active: Vec<(usize, bool)> = Vec::new();
    {
        let hot = hot_lines().lock().unwrap();
        let mem = hp.blk_hot_mem;
        let mut cand: Vec<(u32, usize, bool)> = Vec::new();
        for l in 0..n_lines {
            if limits[l] <= 1e-6
                || local_bounds.as_ref().map_or(false, |local| local.certified[l])
            {
                continue;
            }
            for &up in &[true, false] {
                let last = hot.get(l * 2 + up as usize).copied().unwrap_or(0);
                if last == 0 || (mem > 0 && epoch.saturating_sub(last) as usize >= mem) {
                    continue;
                }
                cand.push((last, l, up));
            }
        }
        cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for &(_, l, up) in cand.iter() {
            if active.len() >= hp.blk_row_cap {
                break;
            }
            in_active[l * 2 + up as usize] = true;
            active.push((l, up));
        }
    }
    if hp.step_dual != 0 {
        let pilot = prem_out.is_some();
        let use_cache = hp.search_basis_reuse >= if pilot { 2 } else { 1 };
        let fence_norms = flow_cache.filter(|_| hp.search_flow_fence).map(|cache| {
            cache.lock().unwrap().fence_norms.get_or_init(|| {
                std::sync::Arc::new(flow_fence::line_norms(sens))
            }).clone()
        });
        let envelope = flow_cache.filter(|_| hp.search_lp_certify && fence_norms.is_none())
            .and_then(|cache| cache.lock().unwrap().flow_envelope.get_or_init(|| {
                fast_lp::FlowEnvelope::new(challenge).map(std::sync::Arc::new)
            }).clone());
        let topology = flow_cache.filter(|_| hp.search_lp_topology)
            .and_then(|cache| cache.lock().unwrap().topology.get_or_init(|| {
                topology75::Book::new(challenge).map(std::sync::Arc::new)
            }).clone());
        let working = bid_pricing::WorkingBids::new(t, pilot, &c_obj, &hi, &col_b, &col_sign);
        let mut dispatch = |mut basis: Option<&mut dual_simplex::BasisSeed>, repeated: bool, cap: usize| {
            if let Some(w) = &working {
                let test = bid_pricing::Certificate{original:&c_obj, group:&col_b, sign:&col_sign, missing:&w.missing, pilot};
                let result = step_lp_warm(
                    challenge,state,sens,hp,&w.cost,&w.upper,&w.group,&w.sign,
                    &active,&bound_of,epoch,prem_out.as_deref_mut(),local_bounds.as_ref(),compact_basic_slacks,
                    screened_lines,basis.as_deref_mut(),repeated,cap,fence_norms.as_deref().map(Vec::as_slice),
                    row_shadow.as_deref_mut(),envelope.as_deref(),&base,topology.as_deref(),Some(&test),
                );
                if result.is_some() { return result; }
            }
            step_lp_warm(
                challenge, state, sens, hp, &c_obj, &hi, &col_b, &col_sign,
                &active, &bound_of, epoch, prem_out.as_deref_mut(), local_bounds.as_ref(), compact_basic_slacks,
                screened_lines, basis, repeated, cap, fence_norms.as_deref().map(Vec::as_slice),
                row_shadow.as_deref_mut(), envelope.as_deref(), &base, topology.as_deref(), None,
            )
        };
        let cap = hp.search_lp_batch.min(hp.blk_add_cap);
        let result = match flow_cache.filter(|_| use_cache) {
            Some(cache) => {
                let mut lock = cache.lock().unwrap();
                let slot = if pilot && hp.search_basis_reuse >= 3 { lock.pilot_slot } else { None };
                let next = if let Some(path) = slot {
                    &mut lock.same_path_basis[path * challenge.num_steps + t]
                } else {
                    &mut lock.lp_basis[usize::from(pilot)]
                };
                let result = dispatch(Some(next), slot.is_some(), cap);
                if result.is_none() && next.loaded {
                    lp67_note(3, 1);
                    dispatch(None, false, cap)
                } else {
                    result
                }
            }
            None => dispatch(None, false, cap),
        };
        if let Some(cand) = result {
            return Some(cand);
        }
        if cap != 0 {
            sp69_note(9, 1);
            if let Some(cand) = dispatch(None, false, 0) {
                return Some(cand);
            }
        }
    }
    let mut rows: Vec<f64> = Vec::new();
    let mut grows: Vec<f64> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();
    let mut tab: Vec<f64> = Vec::new();
    let mut duals: Vec<f64> = Vec::new();
    let mut u = vec![0.0f64; num_b];
    for _round in 0..hp.blk_lazy_rounds.max(1) {
        let m = active.len();
        rhs.clear();
        for &(l, up) in active.iter() {
            rhs.push(bound_of(l, up));
        }
        let dense_rows = |rows: &mut Vec<f64>| {
            rows.clear();
            rows.resize(m * n_vars, 0.0);
            for (i, &(l, up)) in active.iter().enumerate() {
                let sgn = if up { 1.0 } else { -1.0 };
                let row = &mut rows[i * n_vars..(i + 1) * n_vars];
                for j in 0..n_vars {
                    row[j] = sgn * col_sign[j] * sens[l][col_b[j]];
                }
            }
        };
        let _ = &grows;
        dense_rows(&mut rows);
        let sol = block_simplex::solve_max(
            n_vars, m, &c_obj, &lo, &hi, &rows, &rhs, hp.blk_pivot_budget, &mut tab, &mut duals,
        )?;
        for b in 0..num_b {
            u[b] = 0.0;
        }
        for j in 0..n_vars {
            u[col_b[j]] += col_sign[j] * sol[j];
        }
        let mut viol: Vec<(f64, usize, bool)> = Vec::new();
        let mut tight: Vec<(usize, bool)> = Vec::new();
        for l in 0..n_lines {
            if limits[l] <= 1e-6 {
                continue;
            }
            let mut f = 0.0f64;
            for b in 0..num_b {
                f += sens[l][b] * u[b];
            }
            for &up in &[true, false] {
                let lhs = if up { f } else { -f };
                let bnd = bound_of(l, up);
                let k = l * 2 + up as usize;
                if lhs > bnd + 1e-7 {
                    if !in_active[k] {
                        viol.push((lhs - bnd, l, up));
                    }
                    tight.push((l, up));
                } else if in_active[k] && lhs > bnd - hp.blk_drop_tol {
                    tight.push((l, up));
                }
            }
        }
        if viol.is_empty() {
            let mut hot = hot_lines().lock().unwrap();
            if hot.len() < 2 * n_lines {
                hot.resize(2 * n_lines, 0);
            }
            for &(l, up) in tight.iter() {
                hot[l * 2 + up as usize] = epoch;
            }
            drop(hot);
            let mut cand = u.clone();
            clamp_to_bounds(&mut cand, &state.action_bounds);
            if is_flow_feasible(challenge, state, &cand) {
                return Some(cand);
            }
            return None;
        }
        for &(l, up) in active.iter() {
            in_active[l * 2 + up as usize] = false;
        }
        active.clear();
        for &(l, up) in tight.iter() {
            let k = l * 2 + up as usize;
            if !in_active[k] && active.len() < hp.blk_row_cap {
                in_active[k] = true;
                active.push((l, up));
            }
        }
        viol.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal));
        let mut added = 0usize;
        for &(_, l, up) in viol.iter() {
            if added >= hp.blk_add_cap.max(1) || active.len() >= hp.blk_row_cap {
                break;
            }
            let k = l * 2 + up as usize;
            if !in_active[k] {
                in_active[k] = true;
                active.push((l, up));
                added += 1;
            }
        }
    }
    None
}

fn lead_stage_value(
    battery: &Battery,
    dp: &BatteryDP,
    future: usize,
    soc: f64,
    cap: [f64; 2],
    day_ahead: f64,
    shadows: [[f64; 3]; 2],
    scenarios: &[(f64, f64); 5],
    hp: &Hyperparameters,
) -> [f64; 2] {
    let (lo, hi) = compute_action_bounds(battery, soc);
    let lo = lo * cap[0];
    let hi = hi * cap[1];
    let mut best = [[f64::NEG_INFINITY; 5]; 2];
    for action in [lo, lo * 0.5, 0.0, hi * 0.5, hi] {
        let continuation = immediate_profit(battery, action, 0.0)
            + dp_eval_future(dp, future + 1, battery.apply_action_to_soc(action, soc));
        let direction = if action < 0.0 { 2 } else { 1 };
        let signed_penalty = if action < 0.0 { 1.0 } else { -1.0 };
        for arm in 0..2 {
            let mean = day_ahead + hp.pilot_prem_scale * shadows[arm][0];
            let adjustment = signed_penalty * hp.prem_split * hp.pilot_prem_scale
                * shadows[arm][direction];
            for (k, &(multiplier, _)) in scenarios.iter().enumerate() {
                let objective = continuation + action * (mean * multiplier + adjustment) * DELTA_T;
                best[arm][k] = best[arm][k].max(objective);
            }
        }
    }
    std::array::from_fn(|arm| {
        scenarios.iter().zip(best[arm]).map(|(&(_, weight), value)| weight * value).sum()
    })
}

fn lead_inventory_discount(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    hp: &Hyperparameters,
    flow_cache: Option<&Mutex<ExogenousFlowCache>>,
    pilot_prem: &[Vec<[f64; 3]>],
    pilot_tab: &[Vec<[f64; 2]>],
) -> Option<[f64; 100]> {
    let t = state.time_step;
    let future = t + 1;
    if hp.search_lead_strength == 0.0 || t < hp.search_lead_start
        || (t - hp.search_lead_start) % hp.search_lead_stride != 0
        || !capstone_problem(challenge) || future >= challenge.num_steps
        || pilot_tab.len() != challenge.num_batteries
    {
        return None;
    }
    let prior = pilot_prem.get(future)?;
    let market = &challenge.market;
    let da = &market.day_ahead_prices[future];
    let sigma = market.params.volatility;
    let jump = market.params.jump_probability.clamp(0.0, 1.0);
    let alpha = market.params.tail_index.max(2.01);
    let mean_jump = alpha / (alpha - 1.0);
    let moment2 = alpha / (alpha - 2.0);
    let upper_jump = ((moment2 - mean_jump) / (mean_jump - 1.0)).clamp(mean_jump, 80.0);
    let high_mass = jump * (mean_jump - 1.0) / (upper_jump - 1.0);
    let scenarios = [
        (1.0 - 1.7320508075688772 * sigma, (1.0 - jump) / 6.0),
        (1.0, (1.0 - jump) * (2.0 / 3.0)),
        (1.0 + 1.7320508075688772 * sigma, (1.0 - jump) / 6.0),
        (2.0, jump - high_mass),
        (1.0 + upper_jump, high_mass),
    ];
    let probe_state = State {
        time_step: future,
        socs: state.socs.clone(),
        rt_prices: da.clone(),
        exogenous_injections: challenge.exogenous_injections[future].clone(),
        action_bounds: state.action_bounds.clone(),
        total_profit: 0.0,
    };
    let mut probe_hp = *hp;
    probe_hp.step_seg_k = 1;
    let saved_hot = hot_lines().lock().unwrap().clone();
    let saved_epoch = *hot_epoch().lock().unwrap();
    let mut shadow = Vec::new();
    let feasible = solve_step_lp(
        challenge, &probe_state, dps, sens, &probe_hp, Some(&mut shadow), flow_cache, None, None, None,
    ).is_some();
    *hot_lines().lock().unwrap() = saved_hot;
    *hot_epoch().lock().unwrap() = saved_epoch;
    if !feasible || shadow.len() != challenge.num_batteries {
        return None;
    }

    let mut candidates: Vec<_> = prior.iter().zip(&shadow).enumerate().filter_map(|(b, (old, revised))| {
        let change = (old[0] - revised[0]).abs()
            + hp.prem_split * ((old[1] - revised[1]).abs() + (old[2] - revised[2]).abs());
        (change >= 2.0).then_some((change, b))
    }).collect();
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    candidates.truncate(36);
    let mut discount = [0.0; 100];
    for (_, b) in candidates {
        let battery = &challenge.batteries[b];
        let soc = state.socs[b];
        let span = battery.soc_max_mwh - battery.soc_min_mwh;
        let low = (soc - 0.04 * span).max(battery.soc_min_mwh);
        let high = (soc + 0.04 * span).min(battery.soc_max_mwh);
        if high - low <= 1e-8 {
            continue;
        }
        let pair = [prior[b], shadow[b]];
        let cap = pilot_tab[b][future];
        let price = da[battery.node];
        let low_value = lead_stage_value(battery, &dps[b], future, low, cap, price, pair, &scenarios, hp);
        let high_value = lead_stage_value(battery, &dps[b], future, high, cap, price, pair, &scenarios, hp);
        let variation = ((high_value[0] - low_value[0]) - (high_value[1] - low_value[1]))
            / (high - low);
        let cap = 0.20 * price.clamp(12.0, 150.0);
        discount[b] = (hp.search_lead_strength * variation).clamp(-cap, cap);
    }
    Some(discount)
}

struct RecourseAssessment {
    value: [f64; 3],
    gradient: [f64; 100],
}

struct JointRecourse<'a> {
    dps: &'a [BatteryDP],
    sens: &'a [Vec<f64>],
    hp: &'a Hyperparameters,
    flow_cache: Option<&'a Mutex<ExogenousFlowCache>>,
    prices: &'a [Vec<[f64; 2]>],
}

impl JointRecourse<'_> {
    fn closing_quotes(challenge: &Challenge, future: usize) -> [Vec<f64>; 3] {
        let market = &challenge.market;
        let network = &challenge.network;
        let base = &market.day_ahead_prices[future];
        let flows = network.compute_flows(&challenge.exogenous_injections[future - 1]);
        let mut clear = vec![1.0; network.num_nodes];
        for (index, &(from, to)) in network.lines.iter().enumerate() {
            let threshold = network.congestion_threshold * network.flow_limits[index];
            let probability = (flows[index].abs() / threshold).powi(10).min(1.0);
            clear[from] *= 1.0 - probability;
            clear[to] *= 1.0 - probability;
        }
        let alpha = market.params.tail_index;
        let jump = market.params.jump_probability * alpha / (alpha - 1.0);
        let spread = market.params.volatility * (3.0 * constants::RHO_SPATIAL).sqrt();
        [-spread, 0.0, spread].map(|shock| {
            base.iter()
                .zip(&clear)
                .map(|(&price, &free)| {
                    let premium = (1.0 - free) * constants::GAMMA_PRICE * 0.3989422804014327;
                    (price * (1.0 + jump + shock) + premium)
                        .clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX)
                })
                .collect()
        })
    }

    fn closing_offer(
        &self,
        challenge: &Challenge,
        state: &State,
        baseline: &[f64],
        old_discount: Option<&[f64; 100]>,
    ) -> Option<Vec<f64>> {
        let quotes = Self::closing_quotes(challenge, state.time_step + 1);
        let weights = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0];
        let first = self.assess(challenge, state, baseline, &quotes, &weights, true)?;
        let mut updated = old_discount.copied().unwrap_or([0.0; 100]);
        for (index, battery) in challenge.batteries.iter().enumerate() {
            let next = battery.apply_action_to_soc(baseline[index], state.socs[index]);
            let slope = dv_dsoc(&self.dps[index], state.time_step, next);
            let price = quotes[1][battery.node].clamp(12.0, 150.0);
            let gap = slope - updated[index] - first.gradient[index];
            updated[index] += (0.65 * gap).clamp(-0.30 * price, 0.30 * price);
        }
        let mut proposed = solve_step_lp(
            challenge, state, self.dps, self.sens, self.hp,
            None, self.flow_cache, Some(&updated), None, None,
        )?;
        let change: f64 = proposed.iter().zip(baseline).map(|(a, b)| (a - b).abs()).sum();
        if change < 1.0 {
            return None;
        }
        for _ in 0..2 {
            let second = self.assess(challenge, state, &proposed, &quotes, &weights, false)?;
            let gains = std::array::from_fn::<_, 3, _>(|i| second.value[i] - first.value[i]);
            let expected: f64 = weights.iter().zip(gains).map(|(w, gain)| w * gain).sum();
            let downside = gains.into_iter().fold(0.0_f64, f64::min);
            if expected + 0.10 * downside > 1.0 && is_flow_feasible(challenge, state, &proposed) {
                return Some(proposed);
            }
            for ((value, &old), &(lo, hi)) in proposed.iter_mut().zip(baseline).zip(&state.action_bounds) {
                *value = (0.5 * (*value + old)).clamp(lo, hi);
            }
        }
        None
    }

    fn assess(
        &self,
        challenge: &Challenge,
        state: &State,
        first: &[f64],
        quotes: &[Vec<f64>],
        weights: &[f64],
        derivative: bool,
    ) -> Option<RecourseAssessment> {
        let future = state.time_step + 1;
        let batteries = &challenge.batteries;
        let start_profit = challenge.compute_profit(state, first);
        let socs: Vec<f64> = batteries.iter().zip(&state.socs).zip(first)
            .map(|((battery, &soc), &action)| battery.apply_action_to_soc(action, soc))
            .collect();
        let bounds = batteries.iter().zip(&socs)
            .map(|(battery, &soc)| compute_action_bounds(battery, soc))
            .collect();
        let mut next = State {
            time_step: future,
            socs,
            rt_prices: Vec::new(),
            exogenous_injections: challenge.exogenous_injections[future].clone(),
            action_bounds: bounds,
            total_profit: 0.0,
        };
        let mut probe = *self.hp;
        probe.step_seg_k = 1;
        probe.search_direct_live_lp = false;
        let mut shadow = Vec::new();
        let mut result = RecourseAssessment { value: [0.0; 3], gradient: [0.0; 100] };
        for (scenario, quote) in quotes.iter().enumerate() {
            next.rt_prices.clone_from(quote);
            shadow.clear();
            let follow = solve_step_lp(
                challenge, &next, self.dps, self.sens, &probe,
                Some(&mut shadow), self.flow_cache, None, None, None,
            )?;
            if derivative && shadow.len() != batteries.len() {
                return None;
            }
            let mut value = start_profit + challenge.compute_profit(&next, &follow);
            for (b, (battery, dp)) in batteries.iter().zip(self.dps).enumerate() {
                let action = follow[b];
                let end_soc = battery.apply_action_to_soc(action, next.socs[b]);
                value += dp_eval_future(dp, future + 1, end_soc);
                if derivative {
                    let mut slope = dv_dsoc(dp, future, end_soc).max(0.0);
                    let price = next.rt_prices[battery.node] + shadow[b][0];
                    let throughput = action.abs() * DELTA_T;
                    let wear = 2.0 * KAPPA_DEG * throughput / battery.capacity_mwh.powi(2);
                    let tolerance = 1e-8 * battery.capacity_mwh.max(1.0);
                    // The envelope slope normally comes from the remaining DP.
                    // At an empty/full bound, marginal stock instead relaxes
                    // the recourse sale/purchase limit at the cleared price.
                    let closing = super::effort::VARIANT.with(|v| v.get() == 1);
                    if (action > 1e-8 || (closing && action >= 0.0))
                        && end_soc <= battery.soc_min_mwh + tolerance {
                        slope = slope.max(battery.efficiency_discharge * (price - KAPPA_TX - wear));
                    } else if action < -1e-8 && end_soc >= battery.soc_max_mwh - tolerance {
                        slope = slope.min((price + KAPPA_TX + wear) / battery.efficiency_charge);
                    }
                    result.gradient[b] += weights[scenario] * slope.max(0.0);
                }
            }
            result.value[scenario] = value;
        }
        Some(result)
    }

    fn try_action(
        &self,
        challenge: &Challenge,
        state: &State,
        baseline: &[f64],
        old_discount: Option<&[f64; 100]>,
        queue_bids: Option<&[Option<QueueBid<'_>>]>,
    ) -> Option<Vec<f64>> {
        let t = state.time_step;
        let next_prices = self.prices.get(t + 1)?;
        let mut quotes = vec![
            next_prices.iter().map(|p| p[0]).collect(),
            next_prices.iter().map(|p| p[1]).collect(),
        ];
        let weights: &[f64] = if self.hp.search_joint_center {
            quotes.push(challenge.market.day_ahead_prices[t + 1].clone());
            &[0.375, 0.375, 0.25]
        } else {
            &[0.5, 0.5]
        };
        let first = self.assess(challenge, state, baseline, &quotes, weights, true)?;
        let mut updated = old_discount.copied().unwrap_or([0.0; 100]);
        let mut largest_change = 0.0f64;
        for (b, battery) in challenge.batteries.iter().enumerate() {
            let next_soc = battery.apply_action_to_soc(baseline[b], state.socs[b]);
            let current_slope = dv_dsoc(&self.dps[b], t, next_soc).max(0.0);
            let scale = challenge.market.day_ahead_prices[t][battery.node].clamp(12.0, 150.0);
            let cap = 0.25 * scale;
            let change = (self.hp.search_joint_strength * (current_slope - first.gradient[b]))
                .clamp(-cap, cap);
            updated[b] += change;
            largest_change = largest_change.max(change.abs());
        }
        if largest_change < 0.75 {
            return None;
        }
        let alternative = solve_step_lp(
            challenge, state, self.dps, self.sens, self.hp,
            None, self.flow_cache, Some(&updated), queue_bids, None,
        )?;
        let turnover: f64 = baseline.iter().zip(&alternative).map(|(&a, &b)| (a - b).abs()).sum();
        if turnover < 2.0 {
            return None;
        }
        let second = self.assess(challenge, state, &alternative, &quotes, weights, false)?;
        let mut improvement = 0.0;
        let mut worst = 0.0f64;
        for (scenario, weight) in weights.iter().enumerate() {
            let delta = second.value[scenario] - first.value[scenario];
            improvement += weight * delta;
            worst = worst.min(delta);
        }
        (improvement + self.hp.search_joint_risk * worst >= 15.0).then_some(alternative)
    }

    fn improve(
        &self,
        challenge: &Challenge,
        state: &State,
        baseline: &[f64],
        old_discount: Option<&[f64; 100]>,
        queue_bids: Option<&[Option<QueueBid<'_>>]>,
    ) -> Option<Vec<f64>> {
        let t = state.time_step;
        if t < self.hp.search_joint_start || t + 1 >= challenge.num_steps
            || (t - self.hp.search_joint_start) % self.hp.search_joint_stride != 0
        {
            return None;
        }
        // Probe LP hints are private to the decision. They must not seed the
        // next observed time step with a synthetic congestion trajectory.
        let saved_hot = hot_lines().lock().unwrap().clone();
        let saved_epoch = *hot_epoch().lock().unwrap();
        let result = self.try_action(challenge, state, baseline, old_discount, queue_bids);
        *hot_lines().lock().unwrap() = saved_hot;
        *hot_epoch().lock().unwrap() = saved_epoch;
        result
    }
}

fn pilot_unif(rs: &mut u64) -> f64 {
    ((splitmix64(rs) >> 11) as f64) * (1.0 / 9007199254740992.0)
}

fn pilot_normal(rs: &mut u64) -> f64 {
    let u1 = pilot_unif(rs).max(1e-300);
    let u2 = pilot_unif(rs);
    (-2.0 * u1.ln()).sqrt() * (6.283185307179586 * u2).cos()
}

fn antithetic_pilot_prices(
    challenge: &Challenge,
    p_line: &[Vec<f64>],
    rs: &mut u64,
) -> Vec<Vec<[f64; 2]>> {
    let net = &challenge.network;
    let mkt = &challenge.market;
    let n_n = net.num_nodes;
    let rho: f64 = 0.70;
    let common_scale = rho.sqrt();
    let local_scale = (1.0 - rho).sqrt();
    let uniform_max = 1.0 - 1.0 / 9007199254740992.0;
    let mut table = vec![vec![[0.0f64; 2]; n_n]; challenge.num_steps];
    let mut flags = vec![[false; 2]; n_n];
    for t in 0..challenge.num_steps {
        flags.fill([false; 2]);
        for (l, &prob) in p_line[t].iter().enumerate() {
            if prob <= 0.0 {
                continue;
            }
            let u = pilot_unif(rs);
            let (a, b) = net.lines[l];
            for path in 0..2 {
                let draw = if path == 0 { u } else { uniform_max - u };
                if draw < prob {
                    flags[a][path] = true;
                    flags[b][path] = true;
                }
            }
        }
        let z_common = pilot_normal(rs);
        let z_prime = pilot_normal(rs);
        for i in 0..n_n {
            let xi = common_scale * z_common + local_scale * pilot_normal(rs);
            let jump_draw = pilot_unif(rs);
            let pareto_draw = pilot_unif(rs);
            let da = mkt.day_ahead_prices[t][i];
            for path in 0..2 {
                let sign = if path == 0 { 1.0f64 } else { -1.0f64 };
                let mut price = da * (1.0 + mkt.params.volatility * sign * xi);
                if flags[i][path] {
                    price += 20.0 * (sign * z_prime).max(0.0);
                }
                let trigger = if path == 0 { jump_draw } else { uniform_max - jump_draw };
                let tail = if path == 0 { pareto_draw } else { uniform_max - pareto_draw };
                if trigger < mkt.params.jump_probability {
                    price += da * (1.0 - tail.max(1e-10)).powf(-1.0 / mkt.params.tail_index);
                }
                table[t][i][path] = price.clamp(-200.0, 5000.0);
            }
        }
    }
    table
}

fn pilot_line_probabilities(
    challenge: &Challenge,
    flow_cache: Option<&Mutex<ExogenousFlowCache>>,
) -> Vec<Vec<f64>> {
    let net = &challenge.network;
    let n_l = net.flow_limits.len();
    let mut p_line = vec![vec![0.0f64; n_l]; challenge.num_steps];
    for t in 1..challenge.num_steps {
        let f = cached_exogenous_flows(
            challenge, t - 1, &challenge.exogenous_injections[t - 1], flow_cache,
        );
        for l in 0..n_l {
            let lim = net.congestion_threshold * net.flow_limits[l];
            if lim > 0.0 {
                p_line[t][l] = (f[l].abs() / lim).powf(10.0).min(1.0);
            }
        }
    }
    p_line
}

fn pilot_derate(
    challenge: &Challenge,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    hp: &Hyperparameters,
    prem_out: &mut Vec<Vec<[f64; 3]>>,
    flow_cache: Option<&Mutex<ExogenousFlowCache>>,
    cached_pair: Option<&[Vec<[f64; 2]>]>,
    collect_derating: bool,
    mut queue_paths: Option<&mut [Vec<[f64; 2]>]>,
    mut pilot_trace: Option<&mut pilot_distill::PilotTrace>,
    half: Option<(&pilot_distill::PilotTrace, usize, usize)>,
    one_path: Option<usize>,
    mut blocks: Option<(&mut pilot_blocks::PilotBlocks, usize)>,
    mut location: Option<&mut pilot_fleet::ShadowRound>,
) -> Vec<Vec<[f64; 2]>> {
    let n_b = challenge.num_batteries;
    let n_t = challenge.num_steps;
    let net = &challenge.network;
    let n_n = net.num_nodes;
    let n_l = net.flow_limits.len();
    let mkt = &challenge.market;
    let sigma = mkt.params.volatility;
    let pj = mkt.params.jump_probability;
    let alpha = mkt.params.tail_index;
    let rho: f64 = 0.70;
    let mut rs: u64 = instance_hash(challenge) ^ 0x7069_6c6f_745f_7061;
    let p_line;
    let generated;
    let paired_prices = if let Some(pair) = cached_pair {
        p_line = Vec::new();
        pair
    } else {
        p_line = pilot_line_probabilities(challenge, flow_cache);
        if !hp.search_independent_pilot && (n_b, n_t, n_n, n_l) == (if super::NODE_FLEET.with(|v| v.get()!=0) { challenge.num_batteries } else { 100 }, 192, 150, 300)
            && hp.pilot_paths == 2
            && hp.pilot_mean_path == 0
        {
            generated = antithetic_pilot_prices(challenge, &p_line, &mut rs);
            generated.as_slice()
        } else {
            &[]
        }
    };
    let fold_antithetic = !paired_prices.is_empty()
        && ((!collect_derating && hp.search_fold_premium_pass)
            || hp.search_pilot_fold.unwrap_or(hp.pilot_iters == 2 && hp.use_sqdp));
    let pilot_path_count = if fold_antithetic || half.is_some() || one_path.is_some() { 1 } else { hp.pilot_paths };
    let mut covariance = (hp.search_spread_model >= 2 && pilot_path_count == 2 && !paired_prices.is_empty())
        .then(|| conditional_market::PilotPairs::new(n_b, n_t));
    let mut des = vec![[0.0f64; 2]; n_b];
    let mut exe = vec![[0.0f64; 2]; n_b];
    let want_prof = collect_derating && hp.pilot_der_win > 0;
    let mut des_t = vec![vec![[0.0f64; 2]; if want_prof { n_t } else { 0 }]; n_b];
    let mut exe_t = vec![vec![[0.0f64; 2]; if want_prof { n_t } else { 0 }]; n_b];
    let mut flag = vec![false; n_n];
    let mut prices = vec![0.0f64; n_n];
    let mut prem_step: Vec<[f64; 3]> = Vec::new();
    let mut row_shadow=Vec::new();
    let mut hp_lp = *hp;
    if hp.pilot_seg_k > 0 {
        hp_lp.step_seg_k = hp.pilot_seg_k;
    }
    let mut prem_acc = vec![vec![[0.0f64; 3]; n_b]; n_t];
    let paired_history = if hp.search_basis_reuse >= 3 && !fold_antithetic
        && pilot_path_count == 2 && !paired_prices.is_empty()
    {
        flow_cache
    } else {
        None
    };
    for _path in 0..pilot_path_count {
        if let Some(cache) = paired_history {
            let mut cache = cache.lock().unwrap();
            cache.same_path_basis.resize_with(2 * n_t, dual_simplex::BasisSeed::default);
            cache.pilot_slot = Some(_path);
        }
        let mut socs: Vec<f64> = challenge.batteries.iter().map(|b| b.soc_initial_mwh).collect();
        for t in 0..n_t {
            pg_note(if pilot_fleet::is_compact(challenge) { 10 } else { 11 }, 1);
            if let Some(row) = paired_prices.get(t) {
                let price_path = if let Some(selected) = one_path {
                    selected
                } else if let Some((_, selected, _)) = half {
                    selected
                } else if fold_antithetic {
                    (t / hp.search_pilot_stride.max(1)) % 2
                } else {
                    _path
                };
                for i in 0..n_n {
                    prices[i] = row[i][price_path];
                }
            } else {
            for i in 0..n_n {
                flag[i] = false;
            }
            for l in 0..n_l {
                if p_line[t][l] > 0.0 && p_line[t][l] > pilot_unif(&mut rs) {
                    let (a, b) = net.lines[l];
                    flag[a] = true;
                    flag[b] = true;
                }
            }
            let zc = pilot_normal(&mut rs);
            let zeta = pilot_normal(&mut rs).max(0.0);
            if hp.pilot_mean_path != 0 && _path == 0 {
                let mp = if alpha > 1.0 { alpha / (alpha - 1.0) } else { 1.0 };
                for i in 0..n_n {
                    let da = mkt.day_ahead_prices[t][i];
                        prices[i] = da * (1.0 + pj * mp);
                }
                for l in 0..n_l {
                    let (a, b) = net.lines[l];
                    let pl = p_line[t][l];
                    prices[a] += 20.0 * 0.3989422804014327 * pl;
                    prices[b] += 20.0 * 0.3989422804014327 * pl;
                }
            } else {
            for i in 0..n_n {
                let da = mkt.day_ahead_prices[t][i];
                let e = pilot_normal(&mut rs);
                let xi = rho.sqrt() * zc + (1.0 - rho).sqrt() * e;
                let mut p = da * (1.0 + sigma * xi);
                if flag[i] {
                    p += 20.0 * zeta;
                }
                if pilot_unif(&mut rs) < pj {
                    let u = pilot_unif(&mut rs).max(1e-10);
                    p += da * (1.0 - u).powf(-1.0 / alpha);
                }
                prices[i] = p.clamp(-200.0, 5000.0);
            }
            }
            }
            let bounds: Vec<(f64, f64)> = challenge
                .batteries
                .iter()
                .zip(socs.iter())
                .map(|(b, &s)| compute_action_bounds(b, s))
                .collect();
            let state = State {
                time_step: t,
                socs: socs.clone(),
                rt_prices: prices.clone(),
                exogenous_injections: challenge.exogenous_injections[t].clone(),
                action_bounds: bounds.clone(),
                total_profit: 0.0,
            };
            let round = blocks.as_ref().map_or(usize::from(!collect_derating), |(_, round)| *round);
            let approximate = blocks.as_ref().and_then(|(blocks, round)| {
                if !blocks.selected(*round, _path, t) { return None; }
                let chosen = blocks.dispatch(
                    *round, _path, challenge, &state, dps, sens, &hp_lp, flow_cache, &mut prem_step,
                );
                block_note(if chosen.is_some() { 2 + *round } else { 4 + *round }, 1);
                chosen
            });
            row_shadow.clear();
            let u = approximate.unwrap_or_else(|| {
                block_note(round, 1);
                pg_note(6,1);
                pg_note(7,n_b);
                solve_step_lp(
                    challenge, &state, dps, sens, &hp_lp, Some(&mut prem_step), flow_cache, None, None,
                    location.as_ref().map(|_| &mut row_shadow),
                ).unwrap_or_else(|| vec![0.0f64; n_b])
            });
            if let Some(location)=location.as_deref_mut() {
                let sampled=if let Some((_,selected,_))=half {selected}
                    else if fold_antithetic {(t/hp.search_pilot_stride.max(1))%2}
                    else {_path};
                pg_note(9,row_shadow.len());
                location[sampled][t].extend_from_slice(&row_shadow);
            }
            if let Some((blocks, pass)) = blocks.as_mut() {
                if *pass == 0 {
                    blocks.record(_path, challenge, &state, dps, &u, &prem_step);
                } else {
                    blocks.observe_second(_path, challenge, t, &u, &prem_step);
                }
            }
            if let Some(paths) = queue_paths.as_deref_mut() {
                for (record, &action) in paths[t].iter_mut().zip(&u) {
                    if _path == 0 {
                        *record = [action, action];
                    } else if _path == 1 {
                        record[1] = action;
                    }
                }
            }
            if let Some(pairs) = covariance.as_mut() {
                pairs.observe(challenge, t, _path, &prices, &prem_step);
            }
            if prem_step.len() == n_b {
                for b in 0..n_b {
                    for k in 0..3 {
                        prem_acc[t][b][k] += prem_step[b][k];
                    }
                }
            }
            if !collect_derating {
                prem_step.clear();
                // Later passes consume only the nodal premiums. Inventory still follows
                // the feasible LP dispatch so the next clearing sees the same state.
                for ((soc, battery), action) in socs.iter_mut().zip(&challenge.batteries).zip(&u) {
                    *soc = battery.apply_action_to_soc(*action, *soc);
                }
                continue;
            }
            for b in 0..n_b {
                let bat = &challenge.batteries[b];
                let want = if hp.search_pilot_knots > 0 {
                    pilot_knot_action(&dps[b], bat, t, socs[b], prices[bat.node], bounds[b], hp)
                } else {
                    pick_dp_action(&dps[b], bat, t, socs[b], prices[bat.node], bounds[b], hp)
                };
                if let Some(trace) = pilot_trace.as_deref_mut() {
                    let premium = prem_step.get(b).copied().unwrap_or([0.0; 3]);
                    trace.observe(t, b, _path, bat, socs[b], want, u[b], premium);
                }
                if want > 1e-9 {
                    des[b][1] += want;
                    exe[b][1] += u[b].max(0.0).min(want);
                    if want_prof {
                        des_t[b][t][1] += want;
                        exe_t[b][t][1] += u[b].max(0.0).min(want);
                    }
                } else if want < -1e-9 {
                    des[b][0] += -want;
                    exe[b][0] += (-u[b]).max(0.0).min(-want);
                    if want_prof {
                        des_t[b][t][0] += -want;
                        exe_t[b][t][0] += (-u[b]).max(0.0).min(-want);
                    }
                }
                socs[b] = bat.apply_action_to_soc(u[b], socs[b]);
            }
            prem_step.clear();
        }
    }
    if let Some(cache) = paired_history {
        cache.lock().unwrap().pilot_slot = None;
    }
    {
        if let Some(pairs) = covariance { pairs.finish(challenge); }
        if let Some((trace, selected, mode)) = half {
            for (t, row) in prem_acc.iter_mut().enumerate() {
                pilot_distill::complete_pair(trace, t, selected, mode, row);
            }
        }
        let w = hp.pilot_prem_win.max(1) as i64;
        let paths = if half.is_some() { 2.0 } else { pilot_path_count.max(1) as f64 };
        prem_out.clear();
        prem_out.resize(n_t, vec![[0.0f64; 3]; n_b]);
        for t in 0..n_t as i64 {
            let lo = (t - w).max(0) as usize;
            let hi = ((t + w) as usize).min(n_t - 1);
            let k = (hi - lo + 1) as f64 * paths;
            for b in 0..n_b {
                let mut a = [0.0f64; 3];
                for tt in lo..=hi {
                    for j in 0..3 {
                        a[j] += prem_acc[tt][b][j];
                    }
                }
                let output = &mut prem_out[t as usize][b];
                for j in 0..3 {
                    output[j] = a[j] / k;
                }
                let edge_weight = hp.search_premium_edges.clamp(0.0, 1.0);
                if edge_weight > 0.0 {
                    let center = t as usize;
                    // A small net dual can combine substantial costs in both directions.
                    // Only a clear reversal of the net price ends the averaging window.
                    let direction = |row: &[f64; 3]| -> i8 {
                        let threshold = 0.20 * (row[1] + row[2]) + 1e-8;
                        if row[0] > threshold { 1 } else if row[0] < -threshold { -1 } else { 0 }
                    };
                    let sign = direction(&prem_acc[center][b]);
                    if sign != 0 {
                        let mut left = center;
                        while left > lo && direction(&prem_acc[left - 1][b]) != -sign {
                            left -= 1;
                        }
                        let mut right = center;
                        while right < hi && direction(&prem_acc[right + 1][b]) != -sign {
                            right += 1;
                        }
                        if left != lo || right != hi {
                            let mut local = [0.0; 3];
                            for step in &prem_acc[left..=right] {
                                for j in 0..3 {
                                    local[j] += step[b][j];
                                }
                            }
                            let scale = 1.0 / ((right - left + 1) as f64 * paths);
                            for j in 0..3 {
                                output[j] += edge_weight * (local[j] * scale - output[j]);
                            }
                        }
                    }
                }
            }
        }
    }
    if !collect_derating { return Vec::new(); }
    let mut r = vec![[1.0f64; 2]; n_b];
    let mut mean = [0.0f64; 2];
    let mut cnt = [0usize; 2];
    for b in 0..n_b {
        for k in 0..2 {
            if des[b][k] > 1e-9 {
                r[b][k] = exe[b][k] / des[b][k];
                mean[k] += r[b][k];
                cnt[k] += 1;
            }
        }
    }
    for k in 0..2 {
        mean[k] = if cnt[k] > 0 { mean[k] / cnt[k] as f64 } else { 1.0 };
    }
    let level = if hp.dp_power_scale > 0.0 && hp.dp_power_scale < 1.0 { hp.dp_power_scale } else { 1.0 };
    let g = hp.pilot_gamma;
    let shrink = hp.pilot_der_shrink.max(0.0);
    let mut out = vec![vec![[1.0f64; 2]; n_t]; n_b];
    let w = hp.pilot_der_win;
    for b in 0..n_b {
        let mut d = [1.0f64; 2];
        for k in 0..2 {
            d[k] = if g < 0.0 {
                (r[b][k] * (-g)).clamp(0.15, 1.0)
            } else {
                (level * (r[b][k] / mean[k].max(1e-9)).powf(g)).clamp(0.15, 1.0)
            };
        }
        if w == 0 {
            for t in 0..n_t {
                out[b][t] = d;
            }
            continue;
        }
        for t in 0..n_t {
            let lo = t.saturating_sub(w);
            let hi = (t + w).min(n_t - 1);
            let mut dd = d;
            for k in 0..2 {
                let mut sd = 0.0f64;
                let mut se = 0.0f64;
                for tt in lo..=hi {
                    sd += des_t[b][tt][k];
                    se += exe_t[b][tt][k];
                }
                if sd > 1e-9 {
                    let rt = se / sd;
                    let denom = sd + shrink * des[b][k].max(1e-9) / n_t as f64;
                    let wgt = sd / denom.max(1e-12);
                    let rmix = wgt * rt + (1.0 - wgt) * r[b][k];
                    dd[k] = if g < 0.0 {
                        (rmix * (-g)).clamp(0.15, 1.0)
                    } else {
                        (level * (rmix / mean[k].max(1e-9)).powf(g)).clamp(0.15, 1.0)
                    };
                }
            }
            out[b][t] = dd;
        }
        if hp.search_derate_block >= 2 {
            // Pool neighbouring forecasts. A battery then reuses the same
            // feasible action and interpolation geometry throughout each block.
            let block = hp.search_derate_block.clamp(2, 24);
            for segment in out[b].chunks_mut(block) {
                let mut sum = [0.0; 2];
                for ratio in segment.iter() {
                    sum[0] += ratio[0];
                    sum[1] += ratio[1];
                }
                let count = segment.len() as f64;
                segment.fill([sum[0] / count, sum[1] / count]);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn step_lp_warm(
    challenge: &Challenge,
    state: &State,
    sens: &[Vec<f64>],
    hp: &Hyperparameters,
    c_obj: &[f64],
    hi: &[f64],
    col_b: &[usize],
    col_sign: &[f64],
    seed: &[(usize, bool)],
    bound_of: &dyn Fn(usize, bool) -> f64,
    epoch: u32,
    prem_out: Option<&mut Vec<[f64; 3]>>,
    local_bounds: Option<&LocalBoundPresolve>,
    compact_basic_slacks: bool,
    screened_lines: &[bool],
    mut warm_basis: Option<&mut dual_simplex::BasisSeed>,
    repeated: bool,
    sparse_batch: usize,
    fence_norms: Option<&[[f64;2]]>,
    row_shadow: Option<&mut Vec<pilot_fleet::LineShadow>>,
    envelope: Option<&fast_lp::FlowEnvelope>,
    exogenous: &[f64],
    topology: Option<&topology75::Book>,
    certificate: Option<&bid_pricing::Certificate>,
) -> Option<Vec<f64>> {
    let _phase = sp69_guard(10);
    let num_b = challenge.num_batteries;
    let n_lines = sens.len();
    let limits = &challenge.network.flow_limits;
    lp67_note(0, 1);
    sp69_note(0, 1);
    let mut solver = dual_simplex::Solver::new(c_obj, hi, col_b, col_sign, num_b);
    let mut in_model = vec![false; 2 * n_lines];
    let mut model: Vec<(usize, bool)> = Vec::new();
    let mut grow: Vec<f64> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();
    let push_rows = |list: &[(usize, bool)], grow: &mut Vec<f64>, rhs: &mut Vec<f64>| {
        grow.clear();
        rhs.clear();
        for &(l, up) in list.iter() {
            let sg = if up { 1.0 } else { -1.0 };
            let st = grow.len();
            grow.resize(st + num_b, 0.0);
            super::wide::scale_into(&mut grow[st..], &sens[l][..num_b], sg);
            rhs.push(bound_of(l, up));
        }
    };
    let mut screened_seed: Vec<(usize, bool)> = Vec::new();
    let initial_seed = if compact_basic_slacks {
        let box_sol = solver.solution();
        let mut box_u = vec![0.0f64; num_b];
        for j in 0..box_sol.len() {
            box_u[col_b[j]] += col_sign[j] * box_sol[j];
        }
        let finite_box = c_obj.iter().all(|v| v.is_finite())
            && hi.iter().all(|v| v.is_finite())
            && box_u.iter().all(|v| v.is_finite());
        for &(l, up) in seed.iter() {
            let mut activity = 0.0f64;
            let mut magnitude = 0.0f64;
            for b in 0..num_b {
                let term = sens[l][b] * box_u[b];
                activity += term;
                magnitude += term.abs();
            }
            let lhs = if up { activity } else { -activity };
            let bound = bound_of(l, up);
            let slack = bound - lhs;
            let margin = 1e-6 * (1.0 + bound.abs() + magnitude);
            if finite_box
                && lhs.is_finite()
                && bound.is_finite()
                && slack.is_finite()
                && margin.is_finite()
                && slack > margin
            {
                continue;
            }
            screened_seed.push((l, up));
        }
        screened_seed.as_slice()
    } else {
        seed
    };
    let loaded = if let Some(basis) = warm_basis.as_deref_mut() {
        basis.loaded = false;
        if basis.eligible(state.time_step, repeated, hp.blk_row_cap, limits) {
            lp67_note(1, 1);
            push_rows(basis.rows(), &mut grow, &mut rhs);
            model.extend_from_slice(basis.rows());
            basis.loaded = solver.restore(basis, &mut grow, &mut rhs, &mut model, hp.search_basis_reuse >= 4);
            if basis.loaded {
                lp67_note(2, 1);
                lp67_note(7, basis.rows().len() - model.len());
            } else {
                model.clear();
            }
        }
        basis.loaded
    } else {
        false
    };
    if !loaded {
        let seed_len = if sparse_batch == 0 {initial_seed.len()}
            else {initial_seed.len().min(sparse_batch)};
        push_rows(&initial_seed[..seed_len], &mut grow, &mut rhs);
        solver.add_rows(&grow, &rhs);
        model.extend_from_slice(&initial_seed[..seed_len]);
    }
    for &(l, up) in &model {
        in_model[l * 2 + up as usize] = true;
    }
    let mut u = vec![0.0f64; num_b];
    let mut viol: Vec<(f64, usize, bool)> = Vec::new();
    let mut add: Vec<(usize, bool)> = Vec::new();
    let mut fence = fence_norms.map(|norms| flow_fence::FlowFence::new(norms, num_b));
    let shortlist_budget = if sparse_batch > 0 { hp.search_lp_subscan.min(4) } else { 0 };
    let topology_rows=if topology.is_some() {
        (0..n_lines).filter(|&l|limits[l]>1e-6 && screened_lines.get(l)!=Some(&true)).count()
    } else {0};
    let mut projection_error=if topology.is_some() && envelope.is_some() {vec![0.0;n_lines]} else {Vec::new()};
    let compact=usize::from(challenge.network.num_nodes>150);
    if hp.search_lp_topology && topology.is_none() {c75_note(2,1);}
    let mut pending = vec![false; if shortlist_budget > 0 { n_lines } else { 0 }];
    let mut narrow_rounds = 0;
    let mut populated = false;
    for _round in 0..hp.blk_lazy_rounds.max(1) {
        if !solver.solve(
            hp.blk_pivot_budget, hp.search_lp_frontier, hp.search_lp_row_packets, hp.search_lp_pivots,
        ) {
            return None;
        }
        let sol = solver.solution();
        for b in 0..num_b {
            u[b] = 0.0;
        }
        super::wide::scatter_add(&mut u[..num_b], &col_b[..sol.len()], &col_sign[..sol.len()], &sol);
        viol.clear();
        let mut fl = vec![0.0f64; n_lines];
        if let Some(fence) = fence.as_mut() { fence.advance(&u); }
        let mut checked_rows = 0;
        let mut skipped_rows = 0;
        let mut scanned = vec![false; if shortlist_budget > 0 { n_lines } else { 0 }];
        projection_error.fill(0.0);
        let mut scan = |full: bool| {
            let projected=topology.filter(|_|full).and_then(|p|topology75::Projection::new(p,challenge,&u,topology_rows));
            if projected.is_some() {c75_note(compact,1);}
            for l in 0..n_lines {
                if limits[l] <= 1e-6 {
                    continue;
                }
                let resident = in_model[l*2] || in_model[l*2+1];
                if !resident && screened_lines.get(l) == Some(&true) {
                    continue;
                }
                if !full && !resident && !pending[l] {
                    continue;
                }
                if let Some(done) = scanned.get_mut(l) {
                    if *done { continue; }
                    *done = true;
                }
                if let Some(fence) = fence.as_ref() {
                    if !resident && fence.permits_skip(l, bound_of(l,true), bound_of(l,false)) {
                        skipped_rows += 1;
                        continue;
                    }
                }
                if !resident {
                    if let Some((flow,error))=projected.as_ref().and_then(|p|p.certified(l,-bound_of(l,false)-1e-7,bound_of(l,true)+1e-7)) {
                        if !projection_error.is_empty() {
                            fl[l]=flow;
                            projection_error[l]=error;
                        }
                        c75_note(3+compact,1);
                        skipped_rows += 1;
                        continue;
                    }
                }
                checked_rows += 1;
                let f = dot_seq(&sens[l][..num_b], &u[..num_b]);
                fl[l] = f;
                if let Some(fence) = fence.as_mut() { fence.observe(l, f); }
                for &up in &[true, false] {
                    let lhs = if up { f } else { -f };
                    let bnd = bound_of(l, up);
                    if lhs > bnd + 1e-7 && !in_model[l * 2 + up as usize] {
                        viol.push((lhs - bnd, l, up));
                    }
                }
            }
            !viol.is_empty()
        };
        let mut complete = !populated || narrow_rounds >= shortlist_budget
            || _round + 3 >= hp.blk_lazy_rounds;
        if !scan(complete) && !complete {
            complete = true;
            scan(true);
        }
        sp69_note(14, checked_rows);
        sp69_note(15, skipped_rows);
        if complete {
            narrow_rounds = 0;
            if shortlist_budget > 0 && viol.len() > sparse_batch {
                pending.fill(false);
                for &(_, line, _) in &viol { pending[line] = true; }
                populated = true;
            } else {
                populated = false;
            }
        } else {
            narrow_rounds += 1;
            sp69_note(16, 1);
        }
        if viol.is_empty() {
            if let Some(test) = certificate {
                if !test.accepts(state.time_step, num_b, &model, &solver.row_duals(), sens) { return None; }
            }
            let mut cand = u.clone();
            clamp_to_bounds(&mut cand, &state.action_bounds);
            let verified = || {
                let _phase = f74_guard(0);
                if let Some(envelope) = envelope {
                    f74_note(1, 1);
                    c75_note(5,1);
                    if complete && envelope.certify(challenge, state, exogenous, &fl, &u, &cand, screened_lines, &projection_error) {
                        c75_note(6,1);
                        f74_note(2, 1);
                        return true;
                    }
                }
                if envelope.is_some() {c75_note(7,1);}
                f74_note(3, 1);
                is_flow_feasible(challenge, state, &cand)
            };
            let verify_first=loaded || sparse_batch!=0 || row_shadow.is_some();
            if verify_first && !verified() {
                return None;
            }
            let mut hot = hot_lines().lock().unwrap();
            if hot.len() < 2 * n_lines {
                hot.resize(2 * n_lines, 0);
            }
            for &(l, up) in model.iter() {
                let lhs = if up { fl[l] } else { -fl[l] };
                if lhs > bound_of(l, up) - hp.blk_drop_tol {
                    hot[l * 2 + up as usize] = epoch;
                }
            }
            drop(hot);
            if let Some(po) = prem_out {
                let mu = solver.row_duals();
                if let Some(rows)=row_shadow {
                    rows.extend(model.iter().zip(&mu).filter_map(|(&(line,up),&m)|{
                        (m>0.0 && m.is_finite()).then_some((line,up,m))
                    }));
                }
                po.clear();
                po.resize(num_b, [0.0; 3]);
                for (i, &(l, up)) in model.iter().enumerate() {
                    if mu[i] <= 0.0 {
                        continue;
                    }
                    let sg = if up { 1.0 } else { -1.0 };
                    for b in 0..num_b {
                        let term = mu[i] * sg * sens[l][b] / DELTA_T;
                        po[b][0] -= term;
                        if term > 0.0 {
                            po[b][2] += term;
                        } else {
                            po[b][1] -= term;
                        }
                    }
                }
                if let Some(local) = local_bounds {
                    for j in 0..col_b.len() {
                        let b = col_b[j];
                        let side = if col_sign[j] < 0.0 { 0usize } else { 1usize };
                        let (l, up) = match local.sources[b][side] {
                            Some(source) => source,
                            None => continue,
                        };
                        let sg = if up { 1.0f64 } else { -1.0f64 };
                        let coefficient = sg * col_sign[j] * sens[l][b];
                        if !coefficient.is_finite() || coefficient <= EPS {
                            continue;
                        }
                        let line_mu = solver.upper_bound_dual(j) / coefficient;
                        if !line_mu.is_finite() || line_mu <= 0.0 {
                            continue;
                        }
                        for battery in 0..num_b {
                            let term = line_mu * sg * sens[l][battery] / DELTA_T;
                            po[battery][0] -= term;
                            if term > 0.0 {
                                po[battery][2] += term;
                            } else {
                                po[battery][1] -= term;
                            }
                        }
                    }
                }
            }
            if verify_first || verified() {
                if let Some(basis) = warm_basis.as_deref_mut() {
                    solver.remember(basis, &model, state.time_step, if repeated { 52 } else { 80 });
                }
                return Some(cand);
            }
            return None;
        }
        viol.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        let mut kept_rows: Vec<usize> =
            Vec::with_capacity(if compact_basic_slacks { model.len() } else { 0 });
        if compact_basic_slacks {
            for (i, &(l, up)) in model.iter().enumerate() {
                let lhs = if up { fl[l] } else { -fl[l] };
                let bound = bound_of(l, up);
                let slack = bound - lhs;
                let reclaim = if lhs.is_finite()
                    && bound.is_finite()
                    && slack.is_finite()
                    && slack > hp.blk_drop_tol
                {
                    let magnitude: f64 = sens[l].iter().zip(u.iter())
                        .map(|(&a, &x)| (a * x).abs()).sum();
                    let roundoff = 1e-6 * (1.0 + bound.abs() + magnitude);
                    magnitude.is_finite()
                        && solver.basic_slack_reclaimable(
                            i, slack, hp.blk_drop_tol, roundoff,
                        )
                } else {
                    false
                };
                if !reclaim {
                    kept_rows.push(i);
                }
            }
        }
        let resident_rows = if compact_basic_slacks { kept_rows.len() } else { model.len() };
        let add_limit = if sparse_batch == 0 || _round + 4 >= hp.blk_lazy_rounds {
            hp.blk_add_cap.max(1)
        } else {
            (sparse_batch + sparse_batch * (_round / 3) / 2).min(hp.blk_add_cap)
        };
        add.clear();
        for &(_, l, up) in viol.iter() {
            if add.len() >= add_limit || resident_rows + add.len() >= hp.blk_row_cap {
                break;
            }
            add.push((l, up));
        }
        if add.is_empty() {
            return None;
        }
        lp67_note(5, add.len());
        sp69_note(3, add.len());
        push_rows(&add, &mut grow, &mut rhs);
        if resident_rows < model.len() {
            solver.add_rows_compacted(&grow, &rhs, &kept_rows);
            let mut next = 0usize;
            for i in 0..model.len() {
                let (l, up) = model[i];
                if next < kept_rows.len() && kept_rows[next] == i {
                    model[next] = (l, up);
                    next += 1;
                } else {
                    in_model[l * 2 + up as usize] = false;
                }
            }
            model.truncate(resident_rows);
        } else {
            solver.add_rows(&grow, &rhs);
        }
        for &(l, up) in add.iter() {
            in_model[l * 2 + up as usize] = true;
            model.push((l, up));
        }
    }
    None
}

pub fn solve_search_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    search: Option<&Map<String, Value>>,
) -> Result<()> {
    if let Some(search) = search {
        let mut merged = hyperparameters.clone().unwrap_or_default();
        merged.extend(search.clone());
        solve_challenge(challenge, save_solution, &Some(merged))
    } else {
        solve_challenge(challenge, save_solution, hyperparameters)
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let original = challenge;
    let hp = Hyperparameters::parse(hyperparameters)?;
    let fleet = if hp.search_pilot_fleet == 0 {
        super::node_fleet::NodeFleet::new(original, super::NODE_FLEET.with(|v| v.get()))
    } else { None };
    let challenge = fleet.as_ref().map_or(original, |fleet| &fleet.compact);
    let exogenous_flow_cache = if (
        challenge.num_batteries,
        challenge.num_steps,
        challenge.network.num_nodes,
        challenge.network.num_lines,
    ) == (if super::NODE_FLEET.with(|v| v.get()!=0) { challenge.num_batteries } else { 100 }, 192, 150, 300)
        && hp.pilot_paths == 2
        && hp.pilot_mean_path == 0
        && hp.pilot_iters == 2
    {
        Some(Mutex::new(ExogenousFlowCache {
            entries: if super::tile_mode()==0{vec![Vec::new();challenge.num_steps]}else{
                let base=super::grid_inputs::all(challenge);
                challenge.exogenous_injections.iter().zip(base.iter()).map(|(x,y)|vec![(x.clone(),y.clone())]).collect()
            },
            nominal_reach: OnceLock::new(),
            flow_envelope: OnceLock::new(),
            topology: OnceLock::new(),
            fence_norms: OnceLock::new(),
            lp_basis: Default::default(),
            same_path_basis: Vec::new(),
            pilot_slot: None,
            local_bridges: if hp.step_dual != 0 {
                local_bridge_batteries(challenge)
            } else {
                Vec::new()
            },
        }))
    } else {
        None
    };
    let flow_cache = exogenous_flow_cache.as_ref();

    let sigma = challenge.market.params.volatility.max(0.0);
    let p_jump = challenge.market.params.jump_probability.clamp(0.0, 1.0);
    let alpha = challenge.market.params.tail_index;
    let mean_pareto = if alpha > 1.0 {
        alpha / (alpha - 1.0)
    } else {
        50.0
    };
    let second_pareto = if alpha > 2.0 {
        alpha / (alpha - 2.0)
    } else {
        6400.0
    };

    let price_table: Option<Vec<Vec<f64>>> = None;
    let causal_table: Option<Vec<Vec<f64>>> = if hp.rt_prem_scale != 0.0 {
        Some(causal_price_table(challenge, hp.rt_prem_scale))
    } else {
        None
    };
    let price_table_raw: Option<Vec<Vec<f64>>> = price_table.clone();
    let price_table: Option<Vec<Vec<f64>>> = price_table.map(|mut p| {
        let n_t = p.len();
        let n_n = if n_t > 0 { p[0].len() } else { 0 };
        if hp.pt_clip_pct > 0 && hp.pt_clip_pct < 100 && n_t > 1 {
            for node in 0..n_n {
                let mut col: Vec<f64> = (0..n_t).map(|t| p[t][node]).collect();
                col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let cap = percentile(&col, hp.pt_clip_pct, 100);
                for t in 0..n_t {
                    if p[t][node] > cap {
                        p[t][node] = cap;
                    }
                }
            }
        }
        let w = hp.pt_blend.clamp(0.0, 1.0);
        if w < 1.0 {
            for t in 0..n_t {
                for node in 0..n_n {
                    p[t][node] = w * p[t][node]
                        + (1.0 - w) * challenge.market.day_ahead_prices[t][node];
                }
            }
        }
        p
    });
    let pt: Option<&[Vec<f64>]> = price_table.as_deref().or(causal_table.as_deref());
    let pt_raw: Option<&[Vec<f64>]> = price_table_raw.as_deref().or(causal_table.as_deref());
    let pt_plan: Option<&[Vec<f64>]> = if hp.pt_window_only { None } else { pt };
    let (sigma, p_jump) = if price_table.is_some() {
        (sigma * hp.pt_sigma_scale, p_jump * hp.pt_sigma_scale)
    } else {
        (sigma, p_jump)
    };

    let sens = build_sensitivity(challenge);
    let gram = hp.use_gram_incremental_proj.then(OnceLock::new);

    if hp.search_spread_model != 0 { conditional_market::prepare(challenge, hp.search_spread_model); }
    let n_lines = challenge.network.flow_limits.len();
    let mut pilot_tab: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut pilot_prem: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut hp_pass = hp;
    let hp_orig = hp;
    let hp_orig_with_level = hp;
    let sqdp_gain_backup =
        (challenge.num_batteries, challenge.num_steps, challenge.network.num_nodes, n_lines)
            == (if super::NODE_FLEET.with(|v| v.get()!=0) { challenge.num_batteries } else { 100 }, 192, 150, 300)
            && hp.pilot_paths == 2
            && hp.pilot_mean_path == 0
            && hp.pilot_iters == 2;
    if sqdp_gain_backup {
        hp_pass.use_sqdp = !hp.search_pilot_table;
    }
    if hp.search_pilot_table && hp_pass.search_pilot_fold.is_none() {
        hp_pass.search_pilot_fold = Some(true);
    }
    let pilot_target_iters = hp.search_pilot_rounds.map_or_else(
        || if capstone_pilot_path(challenge, &hp) { 1 } else { hp.pilot_iters.max(1) },
        |rounds| rounds.clamp(1, 3),
    );
    let mut queue_paths = (hp.search_queue_mode > 0 && hp.search_queue_strength > 0.0
        && capstone_pilot_path(challenge, &hp))
        .then(|| vec![vec![[0.0; 2]; challenge.num_batteries]; challenge.num_steps]);
    let paired_pilot_prices = if !hp.search_independent_pilot && hp.search_reuse_pilot && pilot_target_iters > 1
        && capstone_pilot_path(challenge, &hp)
    {
        let p_line = pilot_line_probabilities(challenge, flow_cache);
        let mut rs = instance_hash(challenge) ^ 0x7069_6c6f_745f_7061;
        Some(antithetic_pilot_prices(challenge, &p_line, &mut rs))
    } else {
        None
    };
    let pilot_fleet = {
        let _build = pg_guard(3);
        if hp.search_pilot_fleet > 0 && paired_pilot_prices.is_some()
            && pilot_target_iters == 2 && hp.search_spread_model == 0
            && pt_plan.is_none() && queue_paths.is_none()
        {
            let compact_mode=if hp.search_pilot_fleet >= 4 {hp.search_pilot_fleet-2} else {hp.search_pilot_fleet};
            pilot_fleet::PilotFleet::new(challenge, &sens, compact_mode.min(5), &hp,
                paired_pilot_prices.as_deref().unwrap_or_default())
        } else { None }
    };
    let pilot_prices = pilot_fleet.as_ref().zip(paired_pilot_prices.as_deref())
        .map(|(group, prices)| group.extend_pair(challenge,prices));
    let pilot_challenge=pilot_fleet.as_ref().map_or(challenge,|group| &group.compact);
    let pilot_cache=pilot_fleet.as_ref().map_or(flow_cache,|group| Some(group.cache()));
    let public_path_key=instance_hash(challenge);
    let use_distill_trace = (hp.search_pilot_hybrid != 0 || hp.search_pilot_distill > 0.0)
        && paired_pilot_prices.is_some()
        && pilot_target_iters == 2
        && hp.search_pilot_fold == Some(false)
        && !hp.search_fold_premium_pass
        && hp.pilot_no_derate == 0
        && hp.pilot_prem_mode != 0
        && hp.search_pilot_derate_refresh == 0.0
        && hp.search_spread_model == 0
        && queue_paths.is_none();
    // Refinement applies to the two-round, paired relative-hybrid Capstone policy.
    // Other configurations keep their original pilot topology.
    let polish = if hp.search_pilot_fleet == 1 && hp.search_pilot_hybrid == 2
        && use_distill_trace && hp.pilot_paths == 2 && pilot_fleet.is_some()
    {
        hp.search_pilot_polish.min(4)
    } else {
        0
    };
    let mut distill_trace = use_distill_trace.then(|| pilot_distill::PilotTrace::new(pilot_challenge));
    let mut blocks = (hp.search_pilot_blocks != 0 && paired_pilot_prices.is_some()
        && pilot_target_iters == 2 && hp.search_pilot_fold == Some(false)
        && !hp.search_fold_premium_pass && !use_distill_trace
        && hp.pilot_paths == 2 && hp.search_spread_model == 0
        && hp.pilot_no_derate == 0 && hp.search_pilot_derate_refresh == 0.0
    ).then(|| pilot_blocks::PilotBlocks::new(pilot_challenge, pilot_cache, hp.search_pilot_blocks.min(8)));
    let mut location = pilot_fleet.as_ref()
        .filter(|group| hp.search_pilot_fleet >= 4 && group.has_links())
        .map(|_| std::array::from_fn(|_| pilot_fleet::shadow_round(challenge.num_steps)));
    let mut pass = 0usize;
    if hp.pilot_paths > 0 {
        if hp.pilot_soc_levels > 0 {
            hp_pass.dp_soc_levels = hp.pilot_soc_levels.max(2);
        }
        if hp.pilot_gh > 0 {
            hp_pass.dp_gh_points = hp.pilot_gh;
        }
    }
    let (dps, coupling_prems, expected_premiums) = loop {
    let _phase=pg_guard(pass.min(2));
    let compact_until = if matches!(polish, 1 | 2 | 4) { 1 } else { pilot_target_iters };
    let grouping = pilot_fleet.as_ref().filter(|_| pass < compact_until);
    if pass == compact_until {
        if let Some(group)=pilot_fleet.as_ref() {
            pilot_tab=group.expanding_derate(&pilot_tab);
            pilot_prem=group.expanding_premium(&pilot_prem);
            if polish == 1 {
                distill_trace = distill_trace.map(|trace| trace.expanding(group.members()));
            }
            if let Some(shadow)=location.as_ref() {
                let half=(use_distill_trace && hp_orig.search_pilot_hybrid!=0)
                    .then_some(((public_path_key>>13)&1) as usize);
                group.restore_location(challenge,&sens,&mut pilot_prem,shadow,half,&hp_orig);
            }
        }
    }
    let challenge=grouping.map_or(challenge,|group| &group.compact);
    let sens=grouping.map_or(&sens,|group| &group.sens);
    let flow_cache=if grouping.is_some() {pilot_cache} else {flow_cache};
    let paired_pilot_prices=if grouping.is_some() {pilot_prices.as_deref()}
        else {paired_pilot_prices.as_deref()};
    let mut hp = hp_pass;
    let mut premium_hp=hp_orig_with_level;
    if grouping.is_some() && hp.search_pilot_fleet_batch!=0 {
        hp.search_lp_batch=hp.search_pilot_fleet_batch;
        hp.search_lp_subscan=1;
        premium_hp.search_lp_batch=hp.search_pilot_fleet_batch;
        premium_hp.search_lp_subscan=1;
    }
    if hp.search_water_dp != 0 {
        let pilot_stage = hp.pilot_paths > 0 && n_lines > 0 && pass < pilot_target_iters;
        let stage_bit = if pilot_stage { 1 } else { 2 };
        hp.search_water_dp &= if capstone_problem(challenge) { stage_bit } else { 0 };
    }
    let mut derate_tab: Vec<Vec<[f64; 2]>> = if !pilot_tab.is_empty() {
        pilot_tab.clone()
    } else if hp.dp_derate_mode > 0 && n_lines > 0 {
        build_dp_derate(challenge, &sens, &hp)
    } else {
        Vec::new()
    };
    let own_policy=super::self_availability::policy();
    if own_policy>0 && grouping.is_none() && pass>=pilot_target_iters && capstone_problem(challenge) {
        let flows=super::grid_inputs::all(challenge);
        let table=super::self_availability::load(challenge,&flows,true);
        if derate_tab.is_empty(){derate_tab=vec![vec![[1.;2];challenge.num_steps];challenge.num_batteries];}
        for (i,rows)in derate_tab.iter_mut().enumerate(){for (t,limits)in rows.iter_mut().enumerate(){
            for side in 0..2{limits[side]=super::self_availability::adjust(own_policy,1,side,limits[side],table[i*challenge.num_steps+t][side]);}
        }}
    }
    let weights113=super::offer_power::get();
    if grouping.is_none() && pass>=pilot_target_iters && capstone_problem(challenge) && weights113.iter().any(|x|*x!=0.) {
        let context=super::offer_power::Context::new(challenge);
        if derate_tab.is_empty(){derate_tab=vec![vec![[1.;2];challenge.num_steps];challenge.num_batteries];}
        for (i,rows)in derate_tab.iter_mut().enumerate(){for (t,limits)in rows.iter_mut().enumerate(){
            for side in 0..2{limits[side]=context.value(t,challenge.batteries[i].node,limits[side],side,&weights113);}
        }}
    }
    let expected_premiums: Vec<Vec<f64>> = if hp.anticipate_lmp && n_lines > 0 {
        let base_premium = 20.0 * LMP_PREMIUM_SCALE;
        let threshold = LMP_THRESHOLD;
        let n_t = challenge.num_steps;
        let n_b = challenge.num_batteries;
        let mut prem = vec![vec![0.0_f64; n_b]; n_t];
        if hp.use_ratio_avg_premium {
            let mut sum_abs = vec![0.0_f64; n_lines];
            let mut sum_signed = vec![0.0_f64; n_lines];
            for t in 0..n_t {
                let f_exo = super::grid_inputs::row(challenge,t);
                for l in 0..n_lines {
                    sum_abs[l] += f_exo[l].abs();
                    sum_signed[l] += f_exo[l];
                }
            }
            let inv_nt = 1.0 / n_t.max(1) as f64;
            for l in 0..n_lines {
                let limit = challenge.network.flow_limits[l];
                if limit <= 1e-6 { continue; }
                let avg_ratio = sum_abs[l] * inv_nt / limit;
                if avg_ratio > threshold {
                    let proba = ((avg_ratio - threshold) / (1.0 - threshold).max(1e-6))
                        .clamp(0.0, 1.0);
                    let premium = base_premium * shape_proba(proba, hp.premium_shape_gamma);
                    let sign_f = if sum_signed[l] >= 0.0 { 1.0_f64 } else { -1.0_f64 };
                    for b in 0..n_b {
                        let impact = sens[l][b];
                        if impact.abs() > 1e-6 {
                            let delta = -impact * sign_f * premium;
                            for t in 0..n_t {
                                prem[t][b] += delta;
                            }
                        }
                    }
                }
            }
        } else {
            for t in 0..n_t {
                let f_exo = super::grid_inputs::row(challenge,t);
                for l in 0..n_lines {
                    let limit = challenge.network.flow_limits[l];
                    if limit <= 1e-6 { continue; }
                    let ratio = f_exo[l].abs() / limit;
                    if ratio > threshold {
                        let proba = ((ratio - threshold) / (1.0 - threshold).max(1e-6))
                            .clamp(0.0, 1.0);
                        let premium = base_premium * shape_proba(proba, hp.premium_shape_gamma);
                        let sign_f = if f_exo[l] >= 0.0 { 1.0_f64 } else { -1.0_f64 };
                        for b in 0..n_b {
                            let impact = sens[l][b];
                            if impact.abs() > 1e-6 {
                                prem[t][b] += -impact * sign_f * premium;
                            }
                        }
                    }
                }
            }
        }
        prem
    } else {
        vec![vec![0.0_f64; challenge.num_batteries]; challenge.num_steps]
    };

    let expected_premiums: Vec<Vec<f64>> = if !pilot_prem.is_empty() {
        let sc = if hp.pilot_prem_scale > 0.0 { hp.pilot_prem_scale } else { 1.0 };
        let mut e = expected_premiums;
        for t in 0..e.len().min(pilot_prem.len()) {
            for b in 0..e[t].len().min(pilot_prem[t].len()) {
                e[t][b] += sc * pilot_prem[t][b][0];
            }
        }
        e
    } else {
        expected_premiums
    };

    let prem_dir: Vec<Vec<[f64; 2]>> = if hp.prem_split > 0.0 && !pilot_prem.is_empty() {
        let sc = if hp.pilot_prem_scale > 0.0 { hp.pilot_prem_scale } else { 1.0 };
        let k = sc * hp.prem_split;
        let n_b = challenge.num_batteries;
        let n_t = challenge.num_steps;
        (0..n_b)
            .map(|b| {
                (0..n_t)
                    .map(|t| {
                        if t < pilot_prem.len() && b < pilot_prem[t].len() {
                            [k * pilot_prem[t][b][2], -k * pilot_prem[t][b][1]]
                        } else {
                            [0.0, 0.0]
                        }
                    })
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };

    let fleet_soc_norm: f64 = if hp.use_aggregate_reg && !challenge.batteries.is_empty() {
        let n_b = challenge.batteries.len() as f64;
        challenge.batteries.iter().map(|b| {
            let span = (b.soc_max_mwh - b.soc_min_mwh).max(1e-9);
            (b.soc_initial_mwh - b.soc_min_mwh) / span
        }).sum::<f64>() / n_b
    } else {
        0.0
    };

    let hp_pre = {
        let mut h = hp;
        if hp.pre_dp_cheap && hp.ct_premium > 0 && hp.use_ptdf_ct && n_lines > 0 {
            h.dp_soc_levels = (hp.dp_soc_levels / 2).max(17);
            h.dp_action_levels = (hp.dp_action_levels / 2).max(5);
        }
        h
    };
    let dps: Vec<BatteryDP> = challenge
        .batteries
        .iter()
        .enumerate()
        .map(|(b, battery)| {
            let node = battery.node;
            let da_at_node: Vec<f64> = (0..challenge.num_steps)
                .map(|t| plan_price(challenge, pt_plan, t, node) + expected_premiums[t][b])
                .collect();
            build_battery_dp(
                battery,
                derate_tab.get(b).map(|v| v.as_slice()),
                prem_dir.get(b).map(|v| v.as_slice()),
                &da_at_node,
                challenge.num_steps,
                sigma,
                p_jump,
                mean_pareto,
                second_pareto,
                fleet_soc_norm,
                &hp_pre,
                sqdp_gain_backup,
            )
        })
        .collect();

    let coupling_prems: Vec<Vec<f64>> = if hp.use_coupling_cut && n_lines > 0 {
        let n_b = challenge.num_batteries;
        let n_t = challenge.num_steps;
        let base = 20.0 * LMP_PREMIUM_SCALE;
        let threshold = LMP_THRESHOLD;
        let mut action_est = vec![vec![0.0_f64; n_b]; n_t];
        for b in 0..n_b {
            let battery = &challenge.batteries[b];
            let soc_mid = battery.soc_min_mwh
                + (battery.soc_max_mwh - battery.soc_min_mwh) * 0.5;
            for t in 0..n_t {
                let node = battery.node;
                let price =
                    plan_price(challenge, pt_plan, t, node) + expected_premiums[t][b];
                let (lo, hi) = compute_action_bounds(battery, soc_mid);
                action_est[t][b] =
                    pick_dp_action(&dps[b], battery, t, soc_mid, price, (lo, hi), &hp);
            }
        }
        let mut c_prem = vec![vec![0.0_f64; n_b]; n_t];
        for t in 0..n_t {
            let f_exo = super::grid_inputs::row(challenge,t);
            let f_endo: Vec<f64> = (0..n_lines)
                .map(|l| (0..n_b).map(|b| sens[l][b] * action_est[t][b]).sum::<f64>())
                .collect();
            for l in 0..n_lines {
                let limit = challenge.network.flow_limits[l];
                if limit <= 1e-6 {
                    continue;
                }
                let f_total = f_exo[l] + f_endo[l];
                if f_total.abs() <= limit * threshold {
                    continue;
                }
                let delta_ratio = (f_total.abs() - f_exo[l].abs()).max(0.0) / limit;
                if delta_ratio < 1e-6 {
                    continue;
                }
                let coupling_p = base * delta_ratio.clamp(0.0, 1.0);
                let sign_f = if f_total >= 0.0 { 1.0 } else { -1.0 };
                for b in 0..n_b {
                    let impact = sens[l][b];
                    if impact.abs() > 1e-6 {
                        c_prem[t][b] += -impact * sign_f * coupling_p;
                    }
                }
            }
        }
        c_prem
    } else {
        vec![vec![0.0_f64; challenge.num_batteries]; challenge.num_steps]
    };

    let dps = if hp.ct_premium > 0 && hp.use_ptdf_ct && n_lines > 0 {
        let eta = hp.ct_step_eta;
        let ct_scale = 1.0 - hp.ct_ref_kappa;
        let n_b = challenge.num_batteries;
        let n_t = challenge.num_steps;
        let limits = &challenge.network.flow_limits;

        const ACTIVE_SENS_THRESH: f64 = 1e-4;
        let candidate_lines: Vec<usize> = (0..n_lines)
            .filter(|&l| limits[l] > 1e-6 && sens[l].iter().any(|&s| s.abs() > ACTIVE_SENS_THRESH))
            .collect();

        let flows_all = ct_simulate_flows(
            challenge, &dps, &sens, &candidate_lines, &hp, pt_plan, flow_cache,
        );

        let vq_v = hp.ct_vq_v;
        let mut mu_oco = vec![vec![0.0_f64; n_lines]; n_t];
        if vq_v > 0.0 {
            let mut q_virt = vec![0.0_f64; n_lines];
            for t in 0..n_t {
                for &l in &candidate_lines {
                    let limit = limits[l];
                    let viol = flows_all[t][l].abs() - limit;
                    q_virt[l] = (q_virt[l] + viol).max(0.0);
                    mu_oco[t][l] = ((eta * q_virt[l]) / vq_v).min(limit * 0.5);
                }
            }
        } else {
            for t in 0..n_t {
                for &l in &candidate_lines {
                    let limit = limits[l];
                    let viol = flows_all[t][l].abs() - limit;
                    if viol > 0.0 {
                        mu_oco[t][l] = (eta * viol).min(limit * 0.5);
                    }
                }
            }
        }

        let mut ep_ct = expected_premiums.clone();
        let mut touched = vec![false; n_b];
        for t in 0..n_t {
            for &l in &candidate_lines {
                let mu_l = mu_oco[t][l];
                if mu_l <= 1e-12 { continue; }
                let sign = if flows_all[t][l] >= 0.0 { 1.0_f64 } else { -1.0_f64 };
                for b in 0..n_b {
                    let impact = sens[l][b];
                    if impact.abs() > 1e-6 {
                        ep_ct[t][b] -= impact * sign * mu_l * ct_scale;
                        touched[b] = true;
                    }
                }
            }
        }

        if hp.ct_gdd_alpha > 1e-12 {
            for t in 0..n_t {
                for b in 0..n_b {
                    let s_b: f64 = candidate_lines
                        .iter()
                        .map(|&l| {
                            let limit = limits[l];
                            if limit <= 1e-6 {
                                return 0.0;
                            }
                            let v_frac = (flows_all[t][l].abs() - limit).max(0.0) / limit;
                            v_frac * sens[l][b].abs()
                        })
                        .sum();
                    if s_b > 1e-9 {
                        ep_ct[t][b] -= (hp.ct_gdd_alpha * s_b).exp() - 1.0;
                        touched[b] = true;
                    }
                }
            }
        }

        let mut hp_oco = hp;
        if !hp.oco_full_rebuild {
            hp_oco.dp_soc_levels = (hp.dp_soc_levels / 2).max(17);
            hp_oco.dp_action_levels = (hp.dp_action_levels / 2).max(5);
        }
        let dps_r1: Vec<BatteryDP> = challenge
            .batteries
            .iter()
            .enumerate()
            .map(|(b, battery)| {
                if !touched[b] {
                    if hp.pre_dp_cheap {
                        let node = battery.node;
                        let da_at_node: Vec<f64> = (0..n_t)
                            .map(|t| plan_price(challenge, pt_plan, t, node) + expected_premiums[t][b])
                            .collect();
                        build_battery_dp(
                            battery,
                            derate_tab.get(b).map(|v| v.as_slice()),
                            prem_dir.get(b).map(|v| v.as_slice()),
                            &da_at_node,
                            n_t,
                            sigma,
                            p_jump,
                            mean_pareto,
                            second_pareto,
                            fleet_soc_norm,
                            &hp,
                            sqdp_gain_backup,
                        )
                    } else {
                        dps[b].clone()
                    }
                } else {
                    let node = battery.node;
                    let da_ct: Vec<f64> = (0..n_t)
                        .map(|t| plan_price(challenge, pt_plan, t, node) + ep_ct[t][b])
                        .collect();
                    build_battery_dp(
                        battery,
                        derate_tab.get(b).map(|v| v.as_slice()),
                        prem_dir.get(b).map(|v| v.as_slice()),
                        &da_ct,
                        n_t,
                        sigma,
                        p_jump,
                        mean_pareto,
                        second_pareto,
                        fleet_soc_norm,
                        &hp_oco,
                        sqdp_gain_backup,
                    )
                }
            })
            .collect();

        if hp.ct_round2_eta_frac > 1e-12 {
            let flows_r2 = ct_simulate_flows(
                challenge, &dps_r1, &sens, &candidate_lines, &hp, pt_plan, flow_cache,
            );
            let eta2 = eta * hp.ct_round2_eta_frac;
            let mut ep_ct2 = ep_ct.clone();
            let mut touched2 = vec![false; n_b];
            for t in 0..n_t {
                for &l in &candidate_lines {
                    let limit = limits[l];
                    let viol = flows_r2[t][l].abs() - limit;
                    if viol > 0.0 {
                        let mu2 = (eta2 * viol).min(limit * 0.25);
                        if mu2 <= 1e-12 {
                            continue;
                        }
                        let sign = if flows_r2[t][l] >= 0.0 { 1.0_f64 } else { -1.0_f64 };
                        for b in 0..n_b {
                            let impact = sens[l][b];
                            if impact.abs() > 1e-6 {
                                ep_ct2[t][b] -= impact * sign * mu2 * ct_scale;
                                touched2[b] = true;
                            }
                        }
                    }
                }
            }
            challenge
                .batteries
                .iter()
                .enumerate()
                .map(|(b, battery)| {
                    if !touched2[b] {
                        dps_r1[b].clone()
                    } else {
                        let node = battery.node;
                        let da_ct2: Vec<f64> = (0..n_t)
                            .map(|t| plan_price(challenge, pt_plan, t, node) + ep_ct2[t][b])
                            .collect();
                        build_battery_dp(
                            battery,
                            derate_tab.get(b).map(|v| v.as_slice()),
                            prem_dir.get(b).map(|v| v.as_slice()),
                            &da_ct2,
                            n_t,
                            sigma,
                            p_jump,
                            mean_pareto,
                            second_pareto,
                            fleet_soc_norm,
                            &hp_oco,
                            sqdp_gain_backup,
                        )
                    }
                })
                .collect()
        } else {
            dps_r1
        }
    } else {
        dps
    };
    if pass >= 1 && pass < pilot_target_iters && hp_orig.pilot_paths > 0 && n_lines > 0 {
        let mut newp: Vec<Vec<[f64; 3]>> = Vec::new();
        let refresh = hp_orig.search_pilot_derate_refresh;
        let selected = ((public_path_key >> 13) & 1) as usize;
        let half = distill_trace.as_ref().filter(|_| hp_orig.search_pilot_hybrid != 0 && polish < 2)
            .map(|trace| (trace, selected, hp_orig.search_pilot_hybrid.min(2)));
        // A real solve for both public paths at different fleet resolutions.
        // Both paths have the same probability and carry equal weight.
        let mixed = pilot_fleet.as_ref().filter(|_| polish == 4 && dps.iter().all(|dp| dp.levels > 0));
        let new_derate = pilot_derate(
            challenge, &dps, &sens, &premium_hp, &mut newp, flow_cache,
            paired_pilot_prices, refresh > 0.0 && !pilot_tab.is_empty(),
            if pass + 1 == pilot_target_iters { queue_paths.as_deref_mut() } else { None },
            None, half, mixed.map(|_| selected), blocks.as_mut().map(|blocks| (blocks, 1)),
            location.as_mut().map(|shadow| &mut shadow[1]),
        );
        if let Some(group) = mixed {
            let mut compact_hp = hp_orig_with_level;
            if compact_hp.search_pilot_fleet_batch != 0 {
                compact_hp.search_lp_batch = compact_hp.search_pilot_fleet_batch;
                compact_hp.search_lp_subscan = 1;
            }
            let compact_dps = group.scaling_same_node_dps(&dps);
            let mut compact_prem = Vec::new();
            pilot_derate(
                &group.compact, &compact_dps, &group.sens, &compact_hp, &mut compact_prem,
                Some(group.cache()), pilot_prices.as_deref(), false, None, None, None,
                Some(1 - selected), None, None,
            );
            let compact_prem = group.expanding_premium(&compact_prem);
            for (fine, coarse) in newp.iter_mut().flatten().zip(compact_prem.into_iter().flatten()) {
                for side in 0..3 {
                    fine[side] = (fine[side] + coarse[side]) * 0.5;
                }
            }
        }
        for (old, new) in pilot_tab.iter_mut().zip(new_derate) {
            for (old, new) in old.iter_mut().zip(new) {
                for side in 0..2 {
                    old[side] += refresh * (new[side] - old[side]);
                }
            }
        }
        let w = if hp_orig.pilot_avg_mode != 0 {
            pass as f64 / (pass + 1) as f64
        } else {
            hp_orig.pilot_damp.clamp(0.0, 1.0)
        };
        for t in 0..pilot_prem.len().min(newp.len()) {
            for b in 0..pilot_prem[t].len().min(newp[t].len()) {
                for j in 0..3 {
                    pilot_prem[t][b][j] =
                        w * pilot_prem[t][b][j] + (1.0 - w) * newp[t][b][j];
                }
            }
        }
        pass += 1;
        if pass >= pilot_target_iters {
            hp_pass.dp_soc_levels = hp_orig.dp_soc_levels;
            hp_pass.dp_gh_points = hp_orig.dp_gh_points;
        }
        continue;
    }
    if pass == 0 && hp.pilot_paths > 0 && n_lines > 0 {
        pilot_tab = pilot_derate(
            challenge, &dps, &sens, &hp, &mut pilot_prem, flow_cache,
            paired_pilot_prices, hp.pilot_no_derate == 0,
            if pilot_target_iters == 1 { queue_paths.as_deref_mut() } else { None },
            distill_trace.as_mut(), None, None, blocks.as_mut().map(|blocks| (blocks, 0)),
            location.as_mut().map(|shadow| &mut shadow[0]),
        );
        if let Some(blocks) = blocks.as_mut() { blocks.rank(); }
        hp_pass = hp_orig;
        if (2..=4).contains(&polish) {
            // Full-resolution Bellman grid for the second paired clearing.
            hp_pass.pilot_cheap_mid = 0;
        }
        if hp.pilot_no_derate != 0 {
            pilot_tab.clear();
        } else {
            hp_pass.dp_power_scale = 0.0;
        }
        if hp.pilot_prem_mode == 2 {
            hp_pass.ct_premium = 0;
        }
        if hp.pilot_prem_mode == 0 {
            pilot_prem.clear();
        }
        if let (Some(trace), Some(prices)) = (
            if hp_orig.search_pilot_hybrid == 0 && hp_orig.search_pilot_distill > 0.0 { distill_trace.take() } else { None },
            &paired_pilot_prices,
        ) {
            let damping = if hp_orig.pilot_avg_mode != 0 { 0.5 } else { hp_orig.pilot_damp.clamp(0.0, 1.0) };
            pilot_distill::substitute(challenge, &mut pilot_prem, &pilot_tab, &trace, prices,
                damping, hp_orig.search_pilot_distill.clamp(0.0, 2.0));
            pass = pilot_target_iters;
            continue;
        }
        if pilot_target_iters > 1 && hp_pass.pilot_cheap_mid != 0 {
            hp_pass.dp_soc_levels = hp.dp_soc_levels;
            hp_pass.dp_gh_points = hp.dp_gh_points;
        }
        pass = 1;
        continue;
    }
    break (dps, coupling_prems, expected_premiums);
    };

    let cwv_lambda = if hp.use_composite_wv { hp.cwv_lambda } else { 0.0 };
    let delta_cong: Vec<Vec<f64>> = if hp.use_composite_wv {
        let n_b = challenge.num_batteries;
        let n_t = challenge.num_steps;
        let k = hp.cwv_clusters.max(1).min(n_b.max(1));

        if k == 1 {
            let total_cap: f64 =
                challenge.batteries.iter().map(|b| b.capacity_mwh).sum::<f64>().max(1.0);
            let fleet_da: Vec<f64> = (0..n_t)
                .map(|t| {
                    let mut p = 0.0_f64;
                    for batt in challenge.batteries.iter() {
                        p += batt.capacity_mwh * plan_price(challenge, pt_plan, t, batt.node);
                    }
                    p / total_cap
                })
                .collect();
            let fleet_premium: Vec<f64> = (0..n_t)
                .map(|t| expected_premiums[t].iter().sum::<f64>() / (n_b as f64).max(1.0))
                .collect();
            let da_with_cong: Vec<f64> = fleet_da
                .iter()
                .zip(fleet_premium.iter())
                .map(|(da, prem)| da + prem)
                .collect();
            let agg_dp_cong = build_aggregate_dp(
                &challenge.batteries, &da_with_cong, n_t,
                sigma, p_jump, mean_pareto, second_pareto, hp.cwv_agg_levels.max(2),
            );
            let agg_dp_nocong = build_aggregate_dp(
                &challenge.batteries, &fleet_da, n_t,
                sigma, p_jump, mean_pareto, second_pareto, hp.cwv_agg_levels.max(2),
            );
            let e_mid: f64 = challenge
                .batteries
                .iter()
                .map(|b| (b.soc_min_mwh + b.soc_max_mwh) * 0.5)
                .sum();
            let fleet_delta: Vec<f64> = (0..n_t)
                .map(|t| aggregate_dv_dsoc(&agg_dp_cong, t, e_mid)
                        - aggregate_dv_dsoc(&agg_dp_nocong, t, e_mid))
                .collect();
            vec![fleet_delta; n_b]
        } else {
            let exposure: Vec<f64> = (0..n_b)
                .map(|b| expected_premiums.iter().map(|pt| pt[b]).sum::<f64>() / n_t.max(1) as f64)
                .collect();
            let mut sorted_idx: Vec<usize> = (0..n_b).collect();
            sorted_idx.sort_by(|&a, &bi| {
                exposure[a].partial_cmp(&exposure[bi]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut cluster_id = vec![0usize; n_b];
            for (rank, &b_idx) in sorted_idx.iter().enumerate() {
                cluster_id[b_idx] = (rank * k) / n_b;
            }
            let mut cluster_deltas: Vec<Vec<f64>> = Vec::with_capacity(k);
            for ck in 0..k {
                let cluster_bats: Vec<Battery> = (0..n_b)
                    .filter(|&b| cluster_id[b] == ck)
                    .map(|b| challenge.batteries[b].clone())
                    .collect();
                if cluster_bats.is_empty() {
                    cluster_deltas.push(vec![0.0_f64; n_t]);
                    continue;
                }
                let cluster_cap: f64 =
                    cluster_bats.iter().map(|b| b.capacity_mwh).sum::<f64>().max(1.0);
                let cluster_da: Vec<f64> = (0..n_t)
                    .map(|t| {
                        cluster_bats
                            .iter()
                            .map(|b| b.capacity_mwh * plan_price(challenge, pt_plan, t, b.node))
                            .sum::<f64>()
                            / cluster_cap
                    })
                    .collect();
                let cluster_premium: Vec<f64> = (0..n_t)
                    .map(|t| {
                        let (num, denom) = (0..n_b)
                            .filter(|&b| cluster_id[b] == ck)
                            .fold((0.0_f64, 0.0_f64), |(p, w), b| {
                                let cap = challenge.batteries[b].capacity_mwh;
                                (p + cap * expected_premiums[t][b], w + cap)
                            });
                        num / denom.max(1.0)
                    })
                    .collect();
                let da_with_cong: Vec<f64> = cluster_da
                    .iter()
                    .zip(cluster_premium.iter())
                    .map(|(da, prem)| da + prem)
                    .collect();
                let agg_dp_cong = build_aggregate_dp(
                    &cluster_bats, &da_with_cong, n_t,
                    sigma, p_jump, mean_pareto, second_pareto, hp.cwv_agg_levels.max(2),
                );
                let agg_dp_nocong = build_aggregate_dp(
                    &cluster_bats, &cluster_da, n_t,
                    sigma, p_jump, mean_pareto, second_pareto, hp.cwv_agg_levels.max(2),
                );
                let e_mid_cluster: f64 = cluster_bats
                    .iter()
                    .map(|b| (b.soc_min_mwh + b.soc_max_mwh) * 0.5)
                    .sum();
                let cluster_delta: Vec<f64> = (0..n_t)
                    .map(|t| aggregate_dv_dsoc(&agg_dp_cong, t, e_mid_cluster)
                            - aggregate_dv_dsoc(&agg_dp_nocong, t, e_mid_cluster))
                    .collect();
                cluster_deltas.push(cluster_delta);
            }
            (0..n_b).map(|b| cluster_deltas[cluster_id[b]].clone()).collect()
        }
    } else {
        vec![vec![0.0_f64; challenge.num_steps]; challenge.num_batteries]
    };

    let sale_option = TerminalSale::build(challenge, &expected_premiums, hp.search_sale_option);
    let terminal_regions = TerminalRegions::build(challenge, &dps, &sens, &hp, flow_cache);
    let queues = SharedQueues::build(
        challenge, &sens, &hp, flow_cache, &queue_paths,
        paired_pilot_prices.as_deref(), &pilot_tab, &expected_premiums,
    );
    let recourse_prices = if hp.search_joint_strength > 0.0 && capstone_problem(challenge) {
        let probabilities = pilot_line_probabilities(challenge, flow_cache);
        // Independent of the price samples used in the ordinary setup pilots.
        let mut seed = instance_hash(challenge) ^ 0x6a6f_696e_745f_3537;
        antithetic_pilot_prices(challenge, &probabilities, &mut seed)
    } else {
        Vec::new()
    };
    let joint = JointRecourse { dps: &dps, sens: &sens, hp: &hp, flow_cache, prices: &recourse_prices };
    let zero_solution = Solution {
        schedule: vec![vec![0.0; challenge.num_batteries]; challenge.num_steps],
    };
    save_solution(&zero_solution)?;

    let available = fuel_remaining();
    let reserve = available / 28;
    let max_spend = available.saturating_sub(reserve);
    let target_spend = if hp.fuel_budget == 0 {
        max_spend
    } else {
        hp.fuel_budget.min(max_spend)
    };
    let fuel_floor = available - target_spend;
    iter_pool_reset();
    block_lp_reset();
    let rolling_values=std::cell::RefCell::new(None::<RollingCap>);
    let offer_window=std::cell::RefCell::new((usize::MAX,[0.;100]));
    let mut pairs = Vec::new();
    if hp.search_pilot_fleet == 1 && capstone_problem(challenge) {
        for group in pilot_fleet::group_batteries(challenge, &sens, 1, &[]) {
            for (k, &i) in group.iter().enumerate() {
                let a = &challenge.batteries[i];
                if a.node == challenge.network.slack_bus {
                    continue;
                }
                for &j in &group[..k] {
                    if let Some(pair) = LocalPair::new(i, j, a, &challenge.batteries[j]) {
                        pairs.push(pair);
                    }
                }
            }
        }
    }
    let dispatch = |c: &Challenge, s: &State| {
        if fuel_remaining() <= fuel_floor {
            return Ok(vec![0.0; c.num_batteries]);
        }
        let mut discount = terminal_regions.as_ref().and_then(|regions| regions.discount(c, s));
        if let Some(lead) = lead_inventory_discount(
            c, s, &dps, &sens, &hp, flow_cache, &pilot_prem, &pilot_tab,
        ) {
            if let Some(existing) = discount.as_mut() {
                for (combined, extra) in existing.iter_mut().zip(lead) {
                    *combined += extra;
                }
            } else {
                discount = Some(lead);
            }
        }
        if hp.search_late_relief > 0.0 {
            if let Some(values) = discount.as_mut() {
                let ramp=((s.time_step as f64-116.0)/28.0).clamp(0.0,1.0);
                let retain=1.0-ramp*hp.search_late_relief.clamp(0.0,1.0);
                for v in values.iter_mut() {if *v>0.0 { *v*=retain; }}
            }
        }
        if let Some(expert) = expert_inventory_discount(c, s, &dps, &hp) {
            if let Some(existing) = discount.as_mut() {
                for (combined, extra) in existing.iter_mut().zip(expert) {
                    *combined += extra;
                }
            } else {
                discount = Some(expert);
            }
        }
        if let Some(table) = &sale_option {
            table.adjust(c,s,&dps,hp.search_sale_option,discount.get_or_insert([0.0;100]));
        }
        if hp.search_sale_spread > 0 && s.time_step>=110 {
            relative_sale_priority(c,s,hp.search_sale_spread,discount.get_or_insert([0.0;100]));
        }
        if let Some(teach) = teach66_adjust(c, s, &dps, hp.search_teach66, discount.as_ref()) {
            if let Some(existing) = discount.as_mut() {
                for (value, extra) in existing.iter_mut().zip(teach) {
                    *value += extra;
                }
            } else {
                discount = Some(teach);
            }
        }
        if (1..=2).contains(&hp.cash_policy5) && s.time_step+6<c.num_steps {
            let block=s.time_step/6;let mut cached=offer_window.borrow_mut();
            if cached.0!=block {
                let (features,basis)=cash_cap_input(c,s,&dps,discount.as_ref());
                let model=&CAUSAL_OFFERS[hp.cash_policy5-1];
                let gains=model.0.map(|row|{
                    let response=row.iter().zip(features).map(|(a,x)|a*x).sum::<f64>();
                    if response.abs()>model.2{model.1*(0.5*response).tanh()}else{0.}
                });
                for (i,node)in basis.iter().enumerate(){
                    cached.1[i]=gains.iter().zip(node).map(|(a,b)|a*b).sum::<f64>().clamp(-7.,7.);
                }
                cached.0=block;
            }
            let shifted=discount.get_or_insert([0.;100]);
            for (dst,&offer)in shifted[..c.num_batteries].iter_mut().zip(cached.1.iter()){*dst+=offer;}
        }
        if hp.inventory_value83[16]!=0. && s.time_step+2<c.num_steps{
            let f=fleet_stock(c,s);let coeff=&hp.inventory_value83;let out=discount.get_or_insert([0.;100]);
            for (i,quote) in out.iter_mut().enumerate().take(c.num_batteries){
                let x=inventory_features(c,&dps,&pilot_prem,i,s.time_step+1,s.socs[i],f);
                let y=coeff[..16].iter().zip(x).map(|(b,x)|b*x).sum::<f64>();*quote-=coeff[16]*y.clamp(-coeff[17],coeff[17]);
            }
        }
        if hp.rolling_cap>0 && capstone_problem(c){
            let mode=hp.rolling_cap;let t=s.time_step;let stride=match hp.observed_window { 4|5 => 8, 6 => 16, _ if mode>=5 => 12, _ => 18 };
            if t>=12 && (t-12)%stride==0 && t+3<c.num_steps {
                *rolling_values.borrow_mut()=RollingCap::build(c,s,&dps,&sens,&hp,flow_cache,&pilot_prem,&pilot_tab,mode,stride,discount.as_ref().map(|v| &v[..]));
            }
            if let Some(roll)=rolling_values.borrow().as_ref(){
                roll.discount(c,s,mode,hp.observed_window,discount.get_or_insert([0.;100]));
            }
        }
        let bids = queues.as_ref().and_then(|queues| queues.bids(c, s));
        let curve = bids.as_ref().map(|values| &values[..]);
        let mut action = policy(
            c, s, &dps, &sens, &coupling_prems, &hp, &delta_cong, cwv_lambda,
            gram.as_ref(), pt, pt_raw, flow_cache, discount.as_ref().map(|values| &values[..]), curve,
        )?;
        if !recourse_prices.is_empty() && fuel_remaining().saturating_sub(fuel_floor) > 80_000_000_000 {
            if let Some(alternative) = joint.improve(c, s, &action, discount.as_ref(), curve) {
                return Ok(alternative);
            }
        }
        if super::effort::VARIANT.with(|v| v.get() == 1)
            && (2..=6).contains(&(c.num_steps - s.time_step))
            && capstone_problem(c) && c.num_batteries <= 100 && curve.is_none()
            && hp.search_basis_reuse == 0 && recourse_prices.is_empty()
            && fuel_remaining().saturating_sub(fuel_floor) > 80_000_000_000
        {
            let saved_hot = hot_lines().lock().unwrap().clone();
            let saved_epoch = *hot_epoch().lock().unwrap();
            let revised = joint.closing_offer(c, s, &action, discount.as_ref());
            *hot_lines().lock().unwrap() = saved_hot;
            *hot_epoch().lock().unwrap() = saved_epoch;
            if let Some(offer) = revised {
                action = offer;
            }
        }
        for pair in &pairs {
            pair.balance(c, s, &mut action);
        }
        Ok(action)
    };
    let _live_phase=pg_guard(4);
    let solution = match &fleet {
        Some(group) => group.run(original,&dispatch)?,
        None => super::independent_battery::planner::dispatch_independent(original, &dispatch)?,
    };
    save_solution(&solution)?;
    Ok(())
}

fn lp_dispatch_step(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    base_flows: &[f64],
    hp: &Hyperparameters,
) -> Option<Vec<f64>> {
    let num_b = challenge.num_batteries;
    let n_lines_total = sens.len();
    let t = state.time_step;

    let line_indices: Vec<usize> = if hp.lp_max_lines > 0 && hp.lp_max_lines < n_lines_total {
        let limits = &challenge.network.flow_limits;
        let mut scored: Vec<(f64, usize)> = (0..n_lines_total)
            .map(|l| {
                let lim = limits[l];
                let ratio = if lim > 1e-6 { base_flows[l].abs() / lim } else { 0.0 };
                (ratio, l)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(hp.lp_max_lines);
        scored.into_iter().map(|(_, l)| l).collect()
    } else {
        (0..n_lines_total).collect()
    };

    let num_l = line_indices.len();
    let limits = &challenge.network.flow_limits;

    let n = 2 * num_b;
    let m = 4 * num_b + 2 * num_l;

    let mut c_obj = vec![0.0_f64; n];
    let mut a_mat = vec![vec![0.0_f64; n]; m];
    let mut b_vec = vec![0.0_f64; m];

    for b in 0..num_b {
        let battery = &challenge.batteries[b];
        let price = state.rt_prices[battery.node];
        let soc = state.socs[b];
        let dv = dv_dsoc(&dps[b], t, soc);

        c_obj[b] = (price - KAPPA_TX) * DELTA_T - dv * (DELTA_T / ETA_DISCHARGE);
        c_obj[num_b + b] = dv * ETA_CHARGE * DELTA_T - (price + KAPPA_TX) * DELTA_T;

        let (u_min, u_max) = state.action_bounds[b];
        let r = 4 * b;
        a_mat[r][b] = 1.0;
        b_vec[r] = u_max.max(0.0);
        a_mat[r + 1][num_b + b] = 1.0;
        b_vec[r + 1] = (-u_min).max(0.0);
        a_mat[r + 2][b] = DELTA_T / ETA_DISCHARGE;
        b_vec[r + 2] = (soc - battery.soc_min_mwh).max(0.0);
        a_mat[r + 3][num_b + b] = ETA_CHARGE * DELTA_T;
        b_vec[r + 3] = (battery.soc_max_mwh - soc).max(0.0);
    }

    let row_f = 4 * num_b;
    for (li, &l) in line_indices.iter().enumerate() {
        let limit = limits[l];
        let exo = base_flows[l];
        let rp = row_f + 2 * li;
        let rn = rp + 1;
        for b in 0..num_b {
            let ptdf = sens[l][b];
            a_mat[rp][b] += ptdf;
            a_mat[rp][num_b + b] -= ptdf;
            a_mat[rn][b] -= ptdf;
            a_mat[rn][num_b + b] += ptdf;
        }
        b_vec[rp] = (limit - exo).max(0.0);
        b_vec[rn] = (limit + exo).max(0.0);
    }

    let budget = if hp.lp_pivot_budget > 0 { hp.lp_pivot_budget } else { 2000 };
    let (opt_x, _) = lp_solver::lp_solve_with_budget(n, m, &c_obj, &a_mat, &b_vec, budget);
    let opt_x = opt_x?;

    let mut actions = vec![0.0_f64; num_b];
    for b in 0..num_b {
        let d = opt_x[b];
        let c = opt_x[num_b + b];
        let u = d - c;
        let (lo, hi) = state.action_bounds[b];
        actions[b] = u.clamp(lo, hi);
    }
    Some(actions)
}

mod lp_solver {
    const LP_EPS: f64 = 1e-9;

    pub fn lp_solve_with_budget(
        n: usize, m: usize, c: &[f64], a: &[Vec<f64>], b: &[f64], max_pivots: usize,
    ) -> (Option<Vec<f64>>, usize) {
        if b.iter().any(|&x| x < -1e-6) {
            return (None, 0);
        }

        let n_vars = n + m;
        let rhs_col = n_vars;
        let n_cols = n_vars + 1;

        let mut tab = vec![vec![0.0_f64; n_cols]; m + 1];
        for i in 0..m {
            for j in 0..n {
                tab[i][j] = a[i][j];
            }
            tab[i][n + i] = 1.0;
            tab[i][rhs_col] = b[i].max(0.0);
        }
        for j in 0..n {
            tab[m][j] = -c[j];
        }

        let mut basis: Vec<usize> = (n..n + m).collect();
        let mut pivots_used = 0usize;

        for pivot in 0..max_pivots {
            pivots_used = pivot + 1;
            let entering = match (0..n_vars).find(|&j| tab[m][j] < -LP_EPS) {
                Some(j) => j,
                None => break,
            };
            let leaving_row = (0..m)
                .filter(|&i| tab[i][entering] > LP_EPS)
                .min_by(|&i1, &i2| {
                    let r1 = tab[i1][rhs_col] / tab[i1][entering];
                    let r2 = tab[i2][rhs_col] / tab[i2][entering];
                    r1.partial_cmp(&r2).unwrap_or(std::cmp::Ordering::Equal)
                });
            let leaving_row = match leaving_row {
                Some(r) => r,
                None => return (None, 0),
            };

            let pivot_val = tab[leaving_row][entering];
            if pivot_val.abs() < LP_EPS {
                return (None, 0);
            }
            for j in 0..n_cols {
                tab[leaving_row][j] /= pivot_val;
            }
            for i in 0..=m {
                if i != leaving_row {
                    let factor = tab[i][entering];
                    if factor.abs() > 1e-15 {
                        for j in 0..n_cols {
                            tab[i][j] -= factor * tab[leaving_row][j];
                        }
                    }
                }
            }
            basis[leaving_row] = entering;
        }

        let mut x = vec![0.0_f64; n];
        for (i, &bv) in basis.iter().enumerate() {
            if bv < n {
                x[bv] = tab[i][rhs_col].max(0.0);
            }
        }
        (Some(x), pivots_used)
    }
}

struct BlockPlan {
    start_t: usize,
    end_t: usize,
    actions: Vec<Vec<f64>>,
}

fn block_lp_slot() -> &'static Mutex<Option<BlockPlan>> {
    static SLOT: OnceLock<Mutex<Option<BlockPlan>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn block_lp_reset() {
    *block_lp_slot().lock().unwrap() = None;
    hot_lines().lock().unwrap().clear();
    *hot_epoch().lock().unwrap() = 0;
}

fn hot_lines() -> &'static Mutex<Vec<u32>> {
    static HOT: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();
    HOT.get_or_init(|| Mutex::new(Vec::new()))
}

fn hot_epoch() -> &'static Mutex<u32> {
    static EP: OnceLock<Mutex<u32>> = OnceLock::new();
    EP.get_or_init(|| Mutex::new(0))
}

mod bid_pricing {
use std::cell::{Cell, RefCell};

thread_local! {
    static MODE: Cell<usize> = const { Cell::new(0) };
    static PREVIOUS: RefCell<[Option<(usize, Vec<f64>)>;2]> = const { RefCell::new([None,None]) };
}

pub(super) fn configure(mode: usize) {
    MODE.with(|v|v.set(mode));
    PREVIOUS.with(|v|*v.borrow_mut() = [None,None]);
}

pub(super) struct WorkingBids {
    pub cost: Vec<f64>, pub upper: Vec<f64>, pub group: Vec<usize>, pub sign: Vec<f64>,
    pub missing: Vec<usize>,
}

impl WorkingBids {
    pub fn new(step: usize, pilot: bool, cost: &[f64], upper: &[f64],
               group: &[usize], sign: &[f64]) -> Option<Self> {
        let mode = MODE.with(Cell::get);
        if mode == 0 || (pilot && mode & 8 == 0) { return None; }
        let bands = [0., 0.5, 2., 5.];
        let band = bands[mode & 3];
        PREVIOUS.with(|memory| {
            let memory = memory.borrow();
            let prior = memory[usize::from(pilot)].as_ref().filter(|(t,_)| {
                mode & 4 != 0 && t.checked_add(1) == Some(step)
            });
            let mut bids=Self{cost:Vec::new(),upper:Vec::new(),group:Vec::new(),sign:Vec::new(),missing:Vec::new()};
            for (j, &c) in cost.iter().enumerate() {
                let price = prior.and_then(|(_,p)|p.get(group[j])).copied().unwrap_or(0.);
                if c - price*sign[j] < -band {
                    bids.missing.push(j);
                } else {
                    bids.cost.push(c);
                    bids.upper.push(upper[j]);
                    bids.group.push(group[j]);
                    bids.sign.push(sign[j]);
                }
            }
            (bids.cost.len()>0 && bids.missing.len()>=cost.len()/5 && bids.missing.len()>=8).then_some(bids)
        })
    }
}

pub(super) struct Certificate<'a> {
    pub original: &'a [f64], pub group: &'a [usize], pub sign: &'a [f64], pub missing: &'a [usize],
    pub pilot: bool,
}

impl Certificate<'_> {
    pub fn accepts(&self, step: usize, batteries: usize, active: &[(usize,bool)], prices: &[f64], sens: &[Vec<f64>]) -> bool {
        let mut nodal=vec![0.;batteries];
        for (&(line, up), &price) in active.iter().zip(prices) {
            if !price.is_finite() || price < 0. { return false; }
            if price==0. { continue; }
            let signed=if up {price} else {-price};
            for (value, &factor) in nodal.iter_mut().zip(&sens[line]) { *value += signed*factor; }
        }
        // A column held at zero may stay out only if its marginal gain is nonpositive.
        let ok=self.missing.iter().all(|&j| {
            let r=self.original[j] - self.sign[j]*nodal[self.group[j]];
            r.is_finite() && r<=0.
        });
        if MODE.with(Cell::get) & 4 != 0 {
            PREVIOUS.with(|v|v.borrow_mut()[usize::from(self.pilot)] = Some((step,nodal)));
        }
        ok
    }
}
}

pub(super) fn configure_pricing(mode:usize){bid_pricing::configure(mode);}

thread_local! {
    static COUPLED_MODE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COUPLED_BASES: std::cell::RefCell<[dual_simplex::BasisSeed; 2]> = Default::default();
}

pub(super) fn configure_coupled(mode: usize) {
    COUPLED_MODE.with(|v| v.set(mode));
    COUPLED_BASES.with(|v| *v.borrow_mut() = Default::default());
}

pub(super) fn coupled_mode() -> usize { COUPLED_MODE.with(|v| v.get()) }

pub(super) fn dispatch_coupled(
    mode: usize, t: usize, live: bool, report_duals: bool, limits: &[f64],
    base: &[f64], factors: &[f64], possible: &[usize], bounds: &[(f64, f64)],
    cost: &[f64], upper: &[f64], owner: &[(usize, f64)], hints: &[(usize, usize)],
    certified_screen: bool,
) -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let count = bounds.len();
    let (groups, signs): (Vec<_>, Vec<_>) = owner.iter().copied().unzip();
    let mut solver = dual_simplex::Solver::new(cost, upper, &groups, &signs, count);
    let mut seen = vec![[false; 2]; limits.len()];
    let mut model = Vec::new();
    let mut rows = Vec::new();
    let mut rhs = Vec::new();
    let fill = |list: &[(usize, bool)], rows: &mut Vec<f64>, rhs: &mut Vec<f64>| {
        rows.clear();
        rhs.clear();
        for &(line, positive) in list {
            let sign = if positive { 1.0 } else { -1.0 };
            let offset = rows.len();
            rows.resize(offset + count, 0.0);
            super::wide::scale_into(&mut rows[offset..], &factors[line*count..(line+1)*count], sign);
            rhs.push(limits[line] - 1e-7 - sign * base[line]);
        }
    };
    let warm = mode & 2 != 0;
    let restored = warm && COUPLED_BASES.with(|cache| {
        let cache = cache.borrow();
        let seed = &cache[usize::from(live)];
        if !seed.eligible(t, false, 52, limits) { return false; }
        model.extend_from_slice(seed.rows());
        fill(&model, &mut rows, &mut rhs);
        solver.restore(seed, &mut rows, &mut rhs, &mut model, true)
    });
    if !restored {
        if !model.is_empty() {
            solver = dual_simplex::Solver::new(cost, upper, &groups, &signs, count);
            model.clear();
        }
        if mode & 4 == 0 {
            for &(line, side) in hints {
                if line < limits.len() && side < 2 && !seen[line][side] {
                    seen[line][side] = true;
                    model.push((line, side == 0));
                }
            }
        }
        fill(&model, &mut rows, &mut rhs);
        solver.add_rows(&rows, &rhs);
    }
    for &(line, positive) in &model { seen[line][usize::from(!positive)] = true; }
    let mut actions = vec![0.0; count];
    let mut over = Vec::new();
    let budget = if mode & 8 != 0 { 3 } else { 8 };
    for _ in 0..200 {
        if solver.m != 0 && !solver.solve(2048, false, 0, 1) { return None; }
        actions.fill(0.0);
        for (&(battery, sign), quantity) in owner.iter().zip(solver.solution()) {
            actions[battery] += sign * quantity;
        }
        for (action, &(lo, hi)) in actions.iter_mut().zip(bounds) {
            if !action.is_finite() || *action < lo-1e-6 || *action > hi+1e-6 { return None; }
            *action = action.clamp(lo, hi);
        }
        over.clear();
        let mut strict_ok = true;
        for &line in possible {
            let flow = base[line] + super::kernels::dot_seq(&factors[line*count..(line+1)*count], &actions);
            if !flow.is_finite() { return None; }
            if certified_screen { strict_ok &= flow.abs() <= limits[line] - 2e-8; }
            let limit = limits[line] - 1e-7;
            let excess = flow.abs() - limit;
            if excess > 1e-9 {
                let side = usize::from(flow < 0.0);
                if seen[line][side] {
                    if excess > 5e-8 { return None; }
                } else { over.push((excess / limit, line, side)); }
            }
        }
        if over.is_empty() {
            // Final check also covers lines eliminated by the time-step envelope.
            if certified_screen {
                if !strict_ok { return None; }
            } else {
                for (line, row) in factors.chunks_exact(count).enumerate() {
                    let flow = base[line] + super::kernels::dot_seq(row, &actions);
                    if !flow.is_finite() || flow.abs() > limits[line] - 2e-8 { return None; }
                }
            }
            if warm {
                COUPLED_BASES.with(|cache| solver.remember(&mut cache.borrow_mut()[usize::from(live)], &model, t, 52));
            }
            if !report_duals { return Some((actions, Vec::new(), Vec::new())); }
            let mut pi = vec![0.0; count];
            let mut tight = Vec::new();
            for (&(line, positive), price) in model.iter().zip(solver.row_duals()) {
                if !price.is_finite() { return None; }
                if price <= 0.0 { continue; }
                let sign = if positive { 1.0 } else { -1.0 };
                tight.push((line, usize::from(!positive)));
                for (p, &sensitivity) in pi.iter_mut().zip(&factors[line*count..(line+1)*count]) {
                    *p += price * sign * sensitivity;
                }
            }
            return Some((actions, pi, tight));
        }
        over.sort_unstable_by(|a,b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let start = model.len();
        for &(_, line, side) in over.iter().take(budget) {
            seen[line][side] = true;
            model.push((line, side == 0));
        }
        fill(&model[start..], &mut rows, &mut rhs);
        solver.add_rows(&rows, &rhs);
    }
    None
}

mod dual_simplex {
    use super::super::wide;
    const TOL_P: f64 = 1e-9;
    const TOL_PIV: f64 = 1e-10;
    const SCAN_MAX: usize = 32;

// A bounded dual starting basis for the next clearing of this instance.
// Cached variables identify PTDF columns by battery and direction.
#[derive(Clone, Copy)]
enum BasisColumn {
    Segment { group: usize, sign: f64, merit: f64 },
    Slack(usize),
}

#[derive(Default)]
pub(super) struct BasisSeed {
    step: usize,
    pub(super) loaded: bool,
    rows: Vec<(usize, bool)>,
    columns: Vec<BasisColumn>,
    inverse: Vec<f64>,
}

impl BasisSeed {
    pub(super) fn eligible(&self, step: usize, same_step: bool, cap: usize, limits: &[f64]) -> bool {
        (if same_step { self.step == step } else { self.step.checked_add(1) == Some(step) })
            && (3..=cap.min(80)).contains(&self.rows.len())
            && self.rows.iter().all(|&(line, _)| line < limits.len() && limits[line] > 1e-6)
    }

    pub(super) fn rows(&self) -> &[(usize, bool)] {
        &self.rows
    }
}

impl<'a> Solver<'a> {
    // If a slack's basis column is the corresponding unit vector, dropping
    // that constraint and its basic slack reduces the inverse by deletion.
    pub(super) fn remember(&self, seed: &mut BasisSeed, rows: &[(usize, bool)], step: usize, keep_cap: usize) {
        let m = self.m;
        seed.rows.clear();
        seed.columns.clear();
        seed.inverse.clear();
        seed.step = step;
        if rows.len() != m || m > 100 || m < 3 {
            return;
        }
        let n = self.n;
        let keep: Vec<usize> = (0..m).filter(|&j| {
            let slot = self.basic_row[n + j];
            if slot < 0 || self.x[n + j] <= 0.05 {
                return true;
            }
            let slot = slot as usize;
            // Insist on the literal slack column, so the submatrix really is
            // the inverse after deleting that row and variable.
            (0..m).any(|i| self.binv[i * m + j] != if i == slot { 1.0 } else { 0.0 })
        }).collect();
        if keep.len() < 3 || keep.len() > keep_cap {
            return;
        }
        let mut remap = vec![usize::MAX; m];
        for (i, &row) in keep.iter().enumerate() {
            remap[row] = i;
            seed.rows.push(rows[row]);
        }
        for (i, &j) in self.basis.iter().enumerate() {
            let column = if j < n {
                BasisColumn::Segment { group: self.grp[j], sign: self.sgn[j], merit: self.c[j] * self.sgn[j] }
            } else if remap[j - n] != usize::MAX {
                BasisColumn::Slack(remap[j - n])
            } else {
                continue;
            };
            seed.columns.push(column);
            for &row in &keep {
                seed.inverse.push(self.binv[i * m + row]);
            }
        }
    }

    pub(super) fn restore(
        &mut self, seed: &BasisSeed, rows: &mut Vec<f64>, rhs: &mut Vec<f64>,
        lines: &mut Vec<(usize, bool)>, repair: bool,
    ) -> bool {
        let n = self.n;
        let ng = self.ng;
        let mut m = rhs.len();
        if seed.columns.len() != m || seed.inverse.len() != m * m || rows.len() != m * ng {
            return false;
        }
        let mut basis = Vec::with_capacity(m);
        let mut inv = seed.inverse.clone();
        let mut basic = vec![-1i64; n + m];
        let mut column_range = vec![(usize::MAX, 0); ng];
        for (j, &b) in self.grp.iter().enumerate() {
            column_range[b].0 = column_range[b].0.min(j);
            column_range[b].1 = j + 1;
        }
        for (i, &key) in seed.columns.iter().enumerate() {
            let j = match key {
                BasisColumn::Slack(row) => n + row,
                BasisColumn::Segment { group, sign, merit } => {
                    let (a, z) = column_range[group];
                    if a == usize::MAX {
                        return false;
                    }
                    let mut chosen = a;
                    let mut gap = f64::INFINITY;
                    for j in a..z {
                        let distance = (self.c[j] * self.sgn[j] - merit).abs();
                        if self.grp[j] == group && distance < gap {
                            chosen = j;
                            gap = distance;
                        }
                    }
                    if self.sgn[chosen] != sign {
                        // Reversing the sign of a basic PTDF column reverses
                        // the corresponding row of the basis inverse.
                        for v in &mut inv[i*m..(i+1)*m] {
                            *v = -*v;
                        }
                    }
                    chosen
                }
            };
            if basic[j] >= 0 {
                return false;
            }
            basic[j] = i as i64;
            basis.push(j);
        }

        let mut lambda = vec![0.0; m];
        let mut smaller = Vec::new();
        let mut drops = 0;
        loop {
            lambda.resize(m, 0.0);
            lambda.fill(0.0);
            for (i, &j) in basis.iter().enumerate() {
                if j < n && self.c[j] != 0.0 {
                    wide::axpy::<false>(&mut lambda, &inv[i*m..(i+1)*m], self.c[j]);
                }
            }
            let negative = lambda.iter().enumerate().filter(|&(r, &v)| v < -1e-9 && basic[n+r] < 0)
                .min_by(|a, b| a.1.total_cmp(b.1)).map(|(r, _)| r);
            let Some(row) = negative else { break; };
            if !repair || drops == 8 || m <= 3 {
                return false;
            }
            // The deleted row had a negative nonbasic slack price. Removing
            // the row and a structural basis variable projects the old inverse
            // to the remaining model without another factorization.
            let mut leaving = None;
            let mut largest = 1e-6;
            for (i, &j) in basis.iter().enumerate() {
                let magn = inv[i*m + row].abs();
                if j < n && magn.is_finite() && magn > largest {
                    leaving = Some(i);
                    largest = magn;
                }
            }
            let Some(slot) = leaving else { return false; };
            let pivot = inv[slot*m + row];
            smaller.clear();
            smaller.reserve((m-1)*(m-1));
            for i in 0..m {
                if i == slot { continue; }
                let ratio = inv[i*m + row] / pivot;
                for j in 0..m {
                    if j != row {
                        smaller.push(inv[i*m + j] - ratio * inv[slot*m + j]);
                    }
                }
            }
            (inv, smaller) = (smaller, inv);
            basis.remove(slot);
            for j in &mut basis {
                if *j > n + row { *j -= 1; }
            }
            rows.drain(row*ng..(row+1)*ng);
            rhs.remove(row);
            lines.remove(row);
            m -= 1;
            drops += 1;
            basic.resize(n + m, -1);
            basic.fill(-1);
            for (i,&j) in basis.iter().enumerate() {
                basic[j] = i as i64;
            }
        }
        let mut projected = vec![0.0; ng];
        let mut vi = Vec::new();
        let mut vw = Vec::new();
        wide::nonzeros(&lambda, &mut vi, &mut vw);
        wide::acc_rows(&mut projected, rows, ng, &vi, &vw);
        let mut d = vec![0.0; n + m];
        let mut x = vec![0.0; n + m];
        let mut at_upper = vec![false; n + m];
        let mut net = vec![0.0; ng];
        for j in 0..n {
            let reduced = self.sgn[j] * projected[self.grp[j]] - self.c[j];
            if !reduced.is_finite() || !self.hi[j].is_finite() {
                return false;
            }
            if basic[j] >= 0 {
                if reduced.abs() > 1e-7 * (1.0 + self.c[j].abs()) {
                    return false;
                }
            } else {
                d[j] = reduced;
                if reduced < 0.0 {
                    x[j] = self.hi[j];
                    at_upper[j] = true;
                    net[self.grp[j]] += self.sgn[j] * x[j];
                }
            }
        }
        for (r, &value) in lambda.iter().enumerate() {
            let j = n + r;
            if basic[j] < 0 {
                // Slack has no upper bound. A negative reduced cost cannot
                // be repaired by flipping its bound.
                if !value.is_finite() || value < -1e-9 {
                    return false;
                }
                d[j] = value.max(0.0);
            } else if value.abs() > 1e-7 || !value.is_finite() {
                return false;
            }
        }
        let residual: Vec<f64> = rows.chunks_exact(ng).zip(rhs.iter())
            .map(|(row, &bound)| wide::dot_sub(bound, row, &net)).collect();
        let mut primal = vec![0.0; m];
        wide::mat_dots(&inv, m, &residual, &mut primal);
        for (i, &j) in basis.iter().enumerate() {
            if !primal[i].is_finite() || primal[i].abs() > 1e7 {
                return false;
            }
            x[j] = primal[i];
            if j < n {
                net[self.grp[j]] += self.sgn[j] * primal[i];
            }
        }
        // Check the current RHS before exposing any reused floating-point
        // factor to dual simplex. Bounds may still have primal violations.
        for (r, (line, &bound)) in rows.chunks_exact(ng).zip(rhs.iter()).enumerate() {
            let error = wide::dot_sub(bound - x[n + r], line, &net);
            if !error.is_finite() || error.abs() > 2e-7 * (1.0 + bound.abs()) {
                return false;
            }
        }
        self.m = m;
        self.g.extend_from_slice(rows);
        self.x = x;
        self.d = d;
        self.at_upper = at_upper;
        self.basic_row = basic;
        self.basis = basis;
        self.binv = inv;
        true
    }
}


// A structural column block shares a single (group, sign) PTDF vector.
// At a fixed pivot row, every eligible member therefore has the same
// denominator and the same bound orientation.
#[derive(Default)]
pub(super) struct ReducedCostFrontier {
    blocks: Vec<(usize, usize)>,
    heads: Vec<(f64, usize, usize)>,
}

impl ReducedCostFrontier {
    pub(super) fn new(groups: &[usize], signs: &[f64]) -> Self {
        let mut blocks = Vec::with_capacity(groups.len());
        let mut first = 0;
        while first < groups.len() {
            let mut last = first + 1;
            while last < groups.len() && groups[first] == groups[last] && signs[first] == signs[last] {
                last += 1;
            }
            blocks.push((first, last));
            first = last;
        }
        Self { heads: Vec::with_capacity(blocks.len() + 32), blocks }
    }

    fn numerator(d: f64, upper: bool) -> f64 {
        let dj = d * if upper { -1.0 } else { 1.0 };
        if dj > 0.0 { dj } else { 0.0 }
    }

    fn head(
        &self, block: usize, d: &[f64], alpha: &[f64], upper: &[bool], dir: f64,
        flips: &[usize], divisions: &mut usize,
    ) -> Result<Option<(f64, usize, usize)>, ()> {
        let (first, last) = self.blocks[block];
        let mut least = f64::INFINITY;
        let mut winner = usize::MAX;
        for j in first..last {
            let uf = if upper[j] { -1.0 } else { 1.0 };
            if alpha[j] * dir * uf > TOL_PIV && !flips.contains(&j) {
                let numerator = Self::numerator(d[j], upper[j]);
                if !alpha[j].is_finite() || !numerator.is_finite() {
                    return Err(());
                }
                if numerator < least {
                    winner = j;
                    least = numerator;
                }
            }
        }
        if winner == usize::MAX {
            return Ok(None);
        }
        let denominator = alpha[winner].abs();
        let ratio = least / denominator;
        *divisions += 1;
        // Division is monotone but may round distinct numerators to the
        // same result. Bound the possible ties above before comparing the
        // original binary64 ratio, in increasing index order.
        let tie_max = (ratio.next_up() * denominator).next_up();
        for j in first..winner {
            let uf = if upper[j] { -1.0 } else { 1.0 };
            if alpha[j] * dir * uf > TOL_PIV && !flips.contains(&j) {
                let numerator = Self::numerator(d[j], upper[j]);
                if numerator <= tie_max {
                    *divisions += 1;
                    if numerator / denominator == ratio {
                        winner = j;
                        break;
                    }
                }
            }
        }
        Ok(Some((ratio, winner, block)))
    }

    pub(super) fn choose(
        &mut self, n: usize, d: &[f64], alpha: &[f64], upper: &[bool], ubv: &[f64],
        dir: f64, mut slope: f64, flips: &mut Vec<usize>,
    ) -> Option<usize> {
        self.heads.clear();
        flips.clear();
        let mut divisions = 0;
        let result = (|| {
            for block in 0..self.blocks.len() {
                if let Some(head) = self.head(block, d, alpha, upper, dir, flips, &mut divisions).ok()? {
                    self.heads.push(head);
                }
            }
            for j in n..d.len() {
                let uf = if upper[j] { -1.0 } else { 1.0 };
                if alpha[j] * dir * uf > TOL_PIV {
                    let ratio = Self::numerator(d[j], upper[j]) / alpha[j].abs();
                    divisions += 1;
                    if ratio.is_nan() {
                        return None;
                    }
                    self.heads.push((ratio, j, usize::MAX));
                }
            }
            while let Some((idx, &(ratio, j, block))) = self.heads.iter().enumerate().min_by(|a, b| {
                a.1.0.partial_cmp(&b.1.0).unwrap().then(a.1.1.cmp(&b.1.1))
            }) {
                debug_assert!(!ratio.is_nan());
                let span = ubv[j];
                let dec = alpha[j].abs() * span;
                if !(span.is_finite() && slope - dec > TOL_P) {
                    return Some(j);
                }
                if flips.len() == 8 {
                    return None;
                }
                slope -= dec;
                flips.push(j);
                if let Some(head) = self.head(block, d, alpha, upper, dir, flips, &mut divisions).ok()? {
                    self.heads[idx] = head;
                } else {
                    self.heads.swap_remove(idx);
                }
            }
            flips.pop()
        })();
        super::lp67_note(8, divisions);
        super::lp67_note(if result.is_some() { 9 } else { 10 }, 1);
        if result.is_none() {
            flips.clear();
        }
        result
    }
}


#[inline]
fn guarded_ratios<const PRUNE: bool>(
    costs: &[f64],
    row: &[f64],
    at_upper: &[bool],
    bounds: &[f64],
    deficit: f64,
    dir: f64,
    out: &mut Vec<(f64, usize)>,
) -> (bool, usize) {
    let mut any_nan = false;
    let mut first = 0;
    let mut cutoff = f64::INFINITY;
    let mut minimum = f64::INFINITY;
    for (j, ((&a, &u), &d)) in row.iter().zip(at_upper).zip(costs).enumerate() {
        let uf = if u { -1.0 } else { 1.0 };
        if a * dir * uf > TOL_PIV {
            let dj = d * uf;
            let dj = if dj > 0.0 { dj } else { 0.0 };
            let ratio = dj / a.abs();
            if PRUNE && ratio >= cutoff && cutoff.is_finite() {
                continue;
            }
            if PRUNE && deficit - a.abs() * bounds[j] <= TOL_P {
                cutoff = ratio;
            }
            any_nan |= ratio.is_nan();
            if ratio < minimum {
                minimum = ratio;
                first = out.len();
            }
            out.push((ratio, j));
        }
    }
    if PRUNE && any_nan {
        out.clear();
        return guarded_ratios::<false>(costs, row, at_upper, bounds, deficit, dir, out);
    }
    (any_nan, first)
}

// All eligible, non-NaN ratios are +0 or positive, including +infinity.
#[inline(always)]
fn ratio_less(a: (f64, usize), b: (f64, usize)) -> bool {
    let ai = a.0.to_bits();
    let bi = b.0.to_bits();
    (ai < bi) | ((ai == bi) & (a.1 < b.1))
}

#[inline]
fn sift_ratios(heap: &mut [(f64, usize)], mut at: usize) {
    let item = heap[at];
    while at < heap.len() / 2 {
        let mut child = 2 * at + 1;
        if child + 1 < heap.len() && ratio_less(heap[child + 1], heap[child]) {
            child += 1;
        }
        if !ratio_less(heap[child], item) {
            break;
        }
        heap[at] = heap[child];
        at = child;
    }
    heap[at] = item;
}

fn heap_ratio_enter(
    cand: &mut [(f64, usize)],
    upper: &[f64],
    alpha: &[f64],
    mut slope: f64,
    flips: &mut Vec<usize>,
) -> usize {
    let mut left = cand.len();
    loop {
        let j = cand[0].1;
        let span = upper[j];
        let dec = alpha[j].abs() * span;
        if !span.is_finite() || !(slope - dec > TOL_P) {
            return j;
        }
        slope -= dec;
        flips.push(j);
        left -= 1;
        if left == 0 {
            return flips.pop().unwrap();
        }
        cand[0] = cand[left];
        if left == cand.len() - 1 {
            for i in (0..left / 2).rev() {
                sift_ratios(&mut cand[..left], i);
            }
        } else {
            sift_ratios(&mut cand[..left], 0);
        }
    }
}

#[inline]
fn sparse_pivot_masks(row: &[f64], changed: usize) -> Option<[u64; 2]> {
    if row.len() < 12 || row.len() > 64 || changed < 4 {
        return None;
    }
    let mut negative_zero = 0;
    let mut positive_zero = 0;
    for (i, &v) in row.iter().enumerate() {
        let bits = v.to_bits();
        negative_zero |= u64::from(bits == (-0.0f64).to_bits()) << i;
        positive_zero |= u64::from(bits == 0) << i;
    }
    let full = u64::MAX >> (64 - row.len());
    // Keep negative-zero products. Subtracting a positive zero is an
    // identity even when the target entry itself is negative zero.
    if 2 * (negative_zero.count_ones() as usize).min(positive_zero.count_ones() as usize)
        >= row.len()
    {
        return Some([full ^ positive_zero, full ^ negative_zero]);
    }
    let limit = 2 * row.len() / 3;
    let support = [full ^ positive_zero, full ^ negative_zero];
    support.iter().any(|v| v.count_ones() as usize <= limit).then_some(support)
}

#[inline]
fn sparse_pivot_rows(
    row: &[f64],
    args: (&[usize], &[f64]),
    masks: [u64; 2],
    mut dest: impl FnMut(usize) -> *mut f64,
) -> bool {
    let (indices, coefficients) = args;
    if coefficients.iter().any(|a| !a.is_finite()) {
        return false;
    }
    let bound = 2 * row.len() / 3;
    // The caller returns disjoint, live rows of exactly row.len() entries
    // from the two sides of the pivot row.
    for (&i, &a) in indices.iter().zip(coefficients) {
        let target = dest(i);
        let mut active = masks[usize::from(a.is_sign_negative())];
        if active.count_ones() as usize > bound {
            unsafe {
                wide::axpy::<true>(core::slice::from_raw_parts_mut(target, row.len()), row, a);
            }
            continue;
        }
        while active != 0 {
            let j = active.trailing_zeros() as usize;
            unsafe { *target.add(j) -= a * *row.get_unchecked(j) };
            active &= active - 1;
        }
    }
    true
}


    pub struct Solver<'a> {
        n: usize,
        ng: usize,
        pub m: usize,
        c: &'a [f64],
        hi: &'a [f64],
        grp: &'a [usize],
        sgn: &'a [f64],
        g: Vec<f64>,
        x: Vec<f64>,
        d: Vec<f64>,
        at_upper: Vec<bool>,
        basic_row: Vec<i64>,
        basis: Vec<usize>,
        binv: Vec<f64>,
    }

    impl<'a> Solver<'a> {
        pub fn new(c: &'a [f64], hi: &'a [f64], grp: &'a [usize], sgn: &'a [f64], ng: usize) -> Self {
            let n = c.len();
            let mut x = vec![0.0f64; n];
            let mut d = vec![0.0f64; n];
            let mut at_upper = vec![false; n];
            for j in 0..n {
                d[j] = -c[j];
                if c[j] > 0.0 {
                    at_upper[j] = true;
                    x[j] = hi[j];
                }
            }
            Solver {
                n, ng, m: 0, c, hi, grp, sgn, g: Vec::new(), x, d, at_upper,
                basic_row: vec![-1; n], basis: Vec::new(), binv: Vec::new(),
            }
        }

        pub fn basic_slack_reclaimable(
            &self,
            row: usize,
            slack: f64,
            drop_tol: f64,
            roundoff: f64,
        ) -> bool {
            if row >= self.m
                || !slack.is_finite()
                || !drop_tol.is_finite()
                || !roundoff.is_finite()
                || drop_tol < 0.0
                || roundoff <= 0.0
            {
                return false;
            }
            let j = self.n + row;
            let r = self.basic_row[j];
            if r < 0 || r as usize >= self.m {
                return false;
            }
            let r = r as usize;
            let value = self.x[j];
            let floor = drop_tol + roundoff;
            if self.basis[r] != j
                || self.at_upper[j]
                || self.d[j] != 0.0
                || !floor.is_finite()
                || !value.is_finite()
                || value <= floor
                || slack <= floor
                || (value - slack).abs() > roundoff
            {
                return false;
            }
            let tol = 64.0 * f64::EPSILON * self.m.max(1) as f64;
            for i in 0..self.m {
                let entry = self.binv[i * self.m + row];
                let expected = if i == r { 1.0 } else { 0.0 };
                if !entry.is_finite() || (entry - expected).abs() > tol {
                    return false;
                }
            }
            true
        }

        pub fn add_rows(&mut self, rows: &[f64], rhs: &[f64]) {
            let ng = self.ng;
            let k = rhs.len();
            if k == 0 {
                return;
            }
            let n = self.n;
            let m0 = self.m;
            let m1 = m0 + k;
            let mut net = vec![0.0f64; ng];
            {
                let (x, grp, sgn) = (&self.x[..n], &self.grp[..n], &self.sgn[..n]);
                let last = ng - 1;
                for j in 0..n {
                    let xj = x[j];
                    let gj = grp[j].min(last);
                    let nv = net[gj] + sgn[j] * xj;
                    net[gj] = if xj != 0.0 { nv } else { net[gj] };
                }
            }
            let mut nb = vec![0.0f64; m1 * m1];
            for i in 0..m0 {
                nb[i * m1..i * m1 + m0].copy_from_slice(&self.binv[i * m0..i * m0 + m0]);
            }
            let mut rb = vec![0.0f64; m0];
            let mut acc = vec![0.0f64; m0];
            let mut nzi: Vec<usize> = Vec::new();
            let mut nzw: Vec<f64> = Vec::new();
            for r in 0..k {
                let gr = &rows[r * ng..r * ng + ng];
                for i in 0..m0 {
                    let j = self.basis[i];
                    rb[i] = if j < n { self.sgn[j] * gr[self.grp[j]] } else { 0.0 };
                }
                let row = m0 + r;
                wide::nonzeros(&rb, &mut nzi, &mut nzw);
                for v in acc.iter_mut() {
                    *v = 0.0;
                }
                wide::acc_rows(&mut acc, &self.binv, m0, &nzi, &nzw);
                for col in 0..m0 {
                    nb[row * m1 + col] = -acc[col];
                }
                nb[row * m1 + row] = 1.0;
                let v = wide::dot_sub(rhs[r], gr, &net[..ng]);
                self.x.push(v);
                self.d.push(0.0);
                self.at_upper.push(false);
                self.basic_row.push(row as i64);
                self.basis.push(n + row);
                self.g.extend_from_slice(gr);
            }
            self.binv = nb;
            self.m = m1;
        }

        pub fn add_rows_compacted(
            &mut self,
            rows: &[f64],
            rhs: &[f64],
            kept_rows: &[usize],
        ) {
            let k = rhs.len();
            if k == 0 {
                return;
            }
            if kept_rows.len() == self.m {
                self.add_rows(rows, rhs);
                return;
            }
            let n = self.n;
            let ng = self.ng;
            let old_m = self.m;
            let m0 = kept_rows.len();
            let m1 = m0 + k;
            let mut row_map = vec![usize::MAX; old_m];
            for (i, &old) in kept_rows.iter().enumerate() {
                row_map[old] = i;
            }
            let mut kept_basis = Vec::with_capacity(m0);
            for i in 0..old_m {
                let j = self.basis[i];
                if j < n || row_map[j - n] != usize::MAX {
                    kept_basis.push(i);
                }
            }
            let mut nb = vec![0.0f64; m1 * m1];
            for (i, &old_i) in kept_basis.iter().enumerate() {
                for (j, &old_j) in kept_rows.iter().enumerate() {
                    nb[i * m1 + j] = self.binv[old_i * old_m + old_j];
                }
            }
            for (dst, &src) in kept_rows.iter().enumerate() {
                if dst != src {
                    self.g.copy_within(src * ng..(src + 1) * ng, dst * ng);
                    self.x[n + dst] = self.x[n + src];
                    self.d[n + dst] = self.d[n + src];
                    self.at_upper[n + dst] = self.at_upper[n + src];
                }
            }
            self.g.truncate(m0 * ng);
            self.x.truncate(n + m0);
            self.d.truncate(n + m0);
            self.at_upper.truncate(n + m0);
            for (i, &old_i) in kept_basis.iter().enumerate() {
                let j = self.basis[old_i];
                self.basis[i] = if j < n { j } else { n + row_map[j - n] };
            }
            self.basis.truncate(m0);
            self.basic_row.clear();
            self.basic_row.resize(n + m0, -1);
            for i in 0..m0 {
                self.basic_row[self.basis[i]] = i as i64;
            }
            let mut net = vec![0.0f64; ng];
            let last = ng - 1;
            for j in 0..n {
                let xj = self.x[j];
                let gj = self.grp[j].min(last);
                let nv = net[gj] + self.sgn[j] * xj;
                net[gj] = if xj != 0.0 { nv } else { net[gj] };
            }
            let mut rb = vec![0.0f64; old_m];
            let mut acc = vec![0.0f64; old_m];
            let mut nzi: Vec<usize> = Vec::new();
            let mut nzw: Vec<f64> = Vec::new();
            for r in 0..k {
                let gr = &rows[r * ng..r * ng + ng];
                for (i, &old_i) in kept_basis.iter().enumerate() {
                    let j = self.basis[i];
                    rb[old_i] = if j < n { self.sgn[j] * gr[self.grp[j]] } else { 0.0 };
                }
                wide::nonzeros(&rb, &mut nzi, &mut nzw);
                for v in acc.iter_mut() {
                    *v = 0.0;
                }
                wide::acc_rows(&mut acc, &self.binv, old_m, &nzi, &nzw);
                let row = m0 + r;
                for (col, &old_col) in kept_rows.iter().enumerate() {
                    nb[row * m1 + col] = -acc[old_col];
                }
                nb[row * m1 + row] = 1.0;
                let value = wide::dot_sub(rhs[r], gr, &net[..ng]);
                self.x.push(value);
                self.d.push(0.0);
                self.at_upper.push(false);
                self.basic_row.push(row as i64);
                self.basis.push(n + row);
                self.g.extend_from_slice(gr);
            }
            self.binv = nb;
            self.m = m1;
        }

        pub fn row_duals(&self) -> Vec<f64> {
            (0..self.m)
                .map(|i| {
                    let j = self.n + i;
                    if self.basic_row[j] >= 0 { 0.0 } else { self.d[j].max(0.0) }
                })
                .collect()
        }

        pub fn upper_bound_dual(&self, j: usize) -> f64 {
            if j >= self.n || self.basic_row[j] >= 0 || !self.at_upper[j] {
                return 0.0;
            }
            let value = -self.d[j];
            let tol = 64.0 * f64::EPSILON * (1.0 + self.hi[j].abs());
            if value.is_finite() && value > 0.0
                && self.hi[j].is_finite() && self.x[j].is_finite()
                && (self.x[j] - self.hi[j]).abs() <= tol
            {
                value
            } else {
                0.0
            }
        }

        pub fn solution(&self) -> Vec<f64> {
            (0..self.n).map(|j| self.x[j].max(0.0).min(self.hi[j])).collect()
        }

        pub fn solve(
            &mut self, max_pivots: usize, use_frontier: bool, packet_mask: usize, pivot_mask: usize,
        ) -> bool {
            if self.m == 0 {
                return true;
            }
            let guard_ratios = pivot_mask & 1 != 0;
            let sparse_pivot = pivot_mask & 2 != 0;
            let _phase = super::sp69_guard(11);
            let packets = packet_mask & 2 != 0;
            let sparse_flips = packet_mask & 4 != 0;
            super::lp67_note(6, 1);
            super::sp69_note(4, 1);
            super::sp69_note(5, self.m);
            let n = self.n;
            let m = self.m;
            let ng = self.ng;
            let nt = n + m;
            let hi = &self.hi[..n];
            let grp = &self.grp[..n];
            let sgn = &self.sgn[..n];
            let mut ubv = vec![f64::INFINITY; nt];
            ubv[..n].copy_from_slice(hi);
            assert!(
                self.x.len() == nt && self.d.len() == nt && self.at_upper.len() == nt
                    && self.basic_row.len() == nt && self.basis.len() == m
                    && self.binv.len() == m * m && self.g.len() == m * ng && ng > 0
            );
            let glast = ng - 1;
            let mut alpha = vec![0.0f64; nt];
            let mut ga = vec![0.0f64; ng];
            let mut aq = vec![0.0f64; m];
            let mut colq = vec![0.0f64; m];
            let mut tmp = vec![0.0f64; m];
            let mut cand = Vec::with_capacity(nt + 8);
            let mut frontier = use_frontier.then(|| ReducedCostFrontier::new(grp, sgn));
            let mut flips: Vec<usize> = Vec::new();
            let mut dvec = vec![0.0f64; m];
            let mut dnet = vec![0.0f64; ng];
            let mut changed = Vec::new();
            let mut nzi: Vec<usize> = Vec::new();
            let mut nzw: Vec<f64> = Vec::new();
            let mut pivots = 0usize;
            let _ = self.c;
            loop {
                let mut r = usize::MAX;
                let mut worst = TOL_P;
                let mut below = true;
                {
                    let basis = &self.basis[..m];
                    let x = &self.x[..nt];
                    let m8 = m - m % 8;
                    let mut i = 0;
                    unsafe {
                        while i < m8 {
                            for q in 0..8 {
                                let ii = i + q;
                                let k = *basis.get_unchecked(ii);
                                let v = *x.get_unchecked(k);
                                let nv = -v;
                                let c1 = nv > worst;
                                worst = if c1 { nv } else { worst };
                                r = if c1 { ii } else { r };
                                below = if c1 { true } else { below };
                                let u = *ubv.get_unchecked(k);
                                let ex = v - u;
                                let c2 = ex > worst;
                                worst = if c2 { ex } else { worst };
                                r = if c2 { ii } else { r };
                                below = if c2 { false } else { below };
                            }
                            i += 8;
                        }
                        let rem = m - m8;
                        if rem > 0 {
                            let last = rem - 1;
                            for q in 0..7usize {
                                let ii = m8 + if q < last { q } else { last };
                                let on = q < rem;
                                let k = *basis.get_unchecked(ii);
                                let v = *x.get_unchecked(k);
                                let nv = -v;
                                let c1 = on & (nv > worst);
                                worst = if c1 { nv } else { worst };
                                r = if c1 { ii } else { r };
                                below = if c1 { true } else { below };
                                let u = *ubv.get_unchecked(k);
                                let ex = v - u;
                                let c2 = on & (ex > worst);
                                worst = if c2 { ex } else { worst };
                                r = if c2 { ii } else { r };
                                below = if c2 { false } else { below };
                            }
                        }
                    }
                }
                if r == usize::MAX {
                    super::lp67_note(4, pivots);
                    return true;
                }
                if pivots >= max_pivots {
                    super::lp67_note(4, pivots);
                    return false;
                }
                pivots += 1;
                super::sp69_note(6, 1);
                super::sp69_note(7, m);
                super::sp69_note(8, m*m);
                {
                    let rowv = &self.binv[r * m..r * m + m];
                    for v in ga.iter_mut() {
                        *v = 0.0;
                    }
                    wide::nonzeros(rowv, &mut nzi, &mut nzw);
                    wide::acc_rows(&mut ga[..ng], &self.g, ng, &nzi, &nzw);
                    {
                        let al = &mut alpha[..n];
                        let m8 = n - n % 8;
                        let mut j = 0;
                        unsafe {
                            while j < m8 {
                                for q in 0..8 {
                                    let jj = j + q;
                                    *al.get_unchecked_mut(jj) = *sgn.get_unchecked(jj)
                                        * *ga.get_unchecked((*grp.get_unchecked(jj)).min(glast));
                                }
                                j += 8;
                            }
                            for jj in m8..n {
                                *al.get_unchecked_mut(jj) = *sgn.get_unchecked(jj)
                                    * *ga.get_unchecked((*grp.get_unchecked(jj)).min(glast));
                            }
                        }
                    }
                    alpha[n..nt].copy_from_slice(rowv);
                    let basis = &self.basis[..m];
                    unsafe {
                        for i in 0..m {
                            *alpha.get_unchecked_mut(*basis.get_unchecked(i)) = 0.0;
                        }
                    }
                }
                let dir = if below { -1.0f64 } else { 1.0f64 };
                let leave = self.basis[r];
                let initial_slope = if below { -self.x[leave] } else { self.x[leave] - ubv[leave] };
                let enter = frontier.as_mut().and_then(|frontier| frontier.choose(
                    n, &self.d[..nt], &alpha[..nt], &self.at_upper[..nt], &ubv, dir, initial_slope,
                    &mut flips,
                ));
                let q = if let Some(q) = enter {
                    q
                } else {
                    cand.clear();
                    let any_nan = if guard_ratios {
                        let (non_numeric, first) = guarded_ratios::<true>(
                            &self.d[..nt], &alpha[..nt], &self.at_upper[..nt],
                            &ubv, initial_slope, dir, &mut cand,
                        );
                        if !non_numeric && first != 0 {
                            cand.swap(0, first);
                        }
                        super::lp67_note(11, cand.len());
                        super::f74_note(7, cand.len());
                        non_numeric
                    } else {
                        super::lp67_note(11, nt);
                        super::f74_note(7, nt);
                        let mut any_nan = false;
                        cand.resize(nt + 8, (0.0, 0));
                        let mut kc = 0usize;
                        {
                            let at_upper = &self.at_upper[..nt];
                            let d = &self.d[..nt];
                            let al = &alpha[..nt];
                            let cp = cand.as_mut_ptr();
                            let m8 = nt - nt % 8;
                            let mut j0 = 0;
                            unsafe {
                                while j0 < m8 {
                                    for q in 0..8 {
                                        let j = j0 + q;
                                        let uf = if *at_upper.get_unchecked(j) { -1.0f64 } else { 1.0f64 };
                                        let a = *al.get_unchecked(j);
                                        let ok = a * dir * uf > TOL_PIV;
                                        let dj = *d.get_unchecked(j) * uf;
                                        let dj = if dj > 0.0 { dj } else { 0.0 };
                                        let na = -a;
                                        let aa = if a < 0.0 { na } else { a };
                                        let ratio = dj / aa;
                                        *cp.add(kc) = (ratio, j);
                                        any_nan |= ok & ratio.is_nan();
                                        kc += ok as usize;
                                    }
                                    j0 += 8;
                                }
                                for j in m8..nt {
                                    let uf = if *at_upper.get_unchecked(j) { -1.0f64 } else { 1.0f64 };
                                    let a = *al.get_unchecked(j);
                                    let ok = a * dir * uf > TOL_PIV;
                                    let dj = *d.get_unchecked(j) * uf;
                                    let dj = if dj > 0.0 { dj } else { 0.0 };
                                    let na = -a;
                                        let aa = if a < 0.0 { na } else { a };
                                    let ratio = dj / aa;
                                    *cp.add(kc) = (ratio, j);
                                    any_nan |= ok & ratio.is_nan();
                                    kc += ok as usize;
                                }
                            }
                        }
                        cand.truncate(kc);
                        any_nan
                    };
                    super::lp67_note(12, cand.len());
                    if cand.is_empty() {
                        return false;
                    }
                    let cmp = |p1: &(f64, usize), p2: &(f64, usize)| {
                        p1.0.partial_cmp(&p2.0).unwrap_or(core::cmp::Ordering::Equal).then(p1.1.cmp(&p2.1))
                    };
                    let mut slope = initial_slope;
                    flips.clear();
                    let mut q: usize = usize::MAX;
                    if any_nan {
                        const HEAD: usize = 24;
                        let split = if cand.len() > HEAD {
                            cand.select_nth_unstable_by(HEAD - 1, cmp);
                            HEAD
                        } else {
                            cand.len()
                        };
                        cand[..split].sort_unstable_by(cmp);
                        let mut idx = 0usize;
                        while idx < cand.len() {
                            if idx == split && split < cand.len() {
                                cand[split..].sort_unstable_by(cmp);
                            }
                            let j = cand[idx].1;
                            idx += 1;
                            let span = ubv[j];
                            let dec = alpha[j].abs() * span;
                            if span.is_finite() && slope - dec > TOL_P {
                                slope -= dec;
                                flips.push(j);
                            } else {
                                q = j;
                                break;
                            }
                        }
                    } else if guard_ratios {
                        q = heap_ratio_enter(&mut cand, &ubv, &alpha, initial_slope, &mut flips);
                    } else {
                        let cl = cand.len();
                        let mut idx = 0usize;
                        while idx < cl {
                            if idx < SCAN_MAX {
                                let pos = min_pos(&cand, idx);
                                cand.swap(idx, pos);
                            } else if idx == SCAN_MAX {
                                cand[idx..].sort_unstable_by(cmp);
                            }
                            let j = cand[idx].1;
                            idx += 1;
                            let span = ubv[j];
                            let dec = alpha[j].abs() * span;
                            if span.is_finite() && slope - dec > TOL_P {
                                slope -= dec;
                                flips.push(j);
                            } else {
                                q = j;
                                break;
                            }
                        }
                    }
                    if q == usize::MAX {
                        q = flips.pop().unwrap();
                    }
                    q
                };
                if !flips.is_empty() {
                    for v in dvec.iter_mut() {
                        *v = 0.0;
                    }
                    for v in dnet.iter_mut() {
                        *v = 0.0;
                    }
                    let mut any_g = false;
                    for &j in flips.iter() {
                        let delta = if self.at_upper[j] { -ubv[j] } else { ubv[j] };
                        self.x[j] += delta;
                        self.at_upper[j] = !self.at_upper[j];
                        if j < n {
                            dnet[grp[j]] += sgn[j] * delta;
                            any_g = true;
                        } else {
                            dvec[j - n] += delta;
                        }
                    }
                    if any_g {
                        let short_flip = guard_ratios && flips.len() <= 8 && m >= 4;
                        if short_flip {
                            changed.clear();
                            changed.extend(flips.iter().filter(|&&j| j < n).map(|&j| grp[j]));
                            changed.sort_unstable();
                            changed.dedup();
                        } else if sparse_flips {
                            changed.clear();
                            changed.extend(dnet.iter().enumerate().filter_map(|(i, &v)| (v != 0.0).then_some(i)));
                        }
                        if (short_flip || sparse_flips) && changed.len() * 2 < ng {
                            super::row_packets::matrix_sparse(&self.g, ng, &dnet, &changed, &mut tmp);
                            super::f74_note(13, m * (ng - changed.len()));
                            super::f74_note(14, 1);
                        } else if packets {
                            super::row_packets::matrix(&self.g, ng, &dnet[..ng], &mut tmp[..m]);
                            super::f74_note(12, m * ng);
                        } else {
                            wide::mat_dots(&self.g, ng, &dnet[..ng], &mut tmp[..m]);
                        }
                        for i in 0..m {
                            dvec[i] += tmp[i];
                        }
                    }
                    if packets {
                        super::row_packets::matrix(&self.binv, m, &dvec[..m], &mut tmp[..m]);
                        super::f74_note(12, m * m);
                    } else {
                        wide::mat_dots(&self.binv, m, &dvec[..m], &mut tmp[..m]);
                    }
                    for i2 in 0..m {
                        let kb = self.basis[i2];
                        self.x[kb] -= tmp[i2];
                    }
                }
                if q < n {
                    let gq = grp[q];
                    let sq = sgn[q];
                    for k in 0..m {
                        colq[k] = sq * self.g[k * ng + gq];
                    }
                    if packets {
                        super::row_packets::matrix(&self.binv, m, &colq[..m], &mut aq[..m]);
                        super::f74_note(12, m * m);
                    } else {
                        wide::mat_dots(&self.binv, m, &colq[..m], &mut aq[..m]);
                    }
                } else {
                    for i in 0..m {
                        aq[i] = self.binv[i * m + (q - n)];
                    }
                }
                let arq = aq[r];
                if arq.abs() <= TOL_PIV {
                    return false;
                }
                let target = if below { 0.0 } else { ubv[leave] };
                let theta_p = (self.x[leave] - target) / arq;
                self.x[q] += theta_p;
                {
                    let basis = &self.basis[..m];
                    let x = &mut self.x[..nt];
                    unsafe {
                        let m8 = m - m % 8;
                        let mut i = 0;
                        while i < m8 {
                            for t in 0..8 {
                                let k = *basis.get_unchecked(i + t);
                                *x.get_unchecked_mut(k) -= theta_p * *aq.get_unchecked(i + t);
                            }
                            i += 8;
                        }
                        for i in m8..m {
                            let k = *basis.get_unchecked(i);
                            *x.get_unchecked_mut(k) -= theta_p * *aq.get_unchecked(i);
                        }
                    }
                }
                self.x[leave] = target;
                let theta_d = self.d[q] / arq;
                wide::axpy::<true>(&mut self.d[..nt], &alpha[..nt], theta_d);
                self.d[q] = 0.0;
                self.d[leave] = -theta_d;
                self.at_upper[leave] = !below;
                self.at_upper[q] = false;
                self.basic_row[leave] = -1;
                self.basic_row[q] = r as i64;
                self.basis[r] = q;
                let inv = 1.0 / arq;
                wide::scale(&mut self.binv[r * m..r * m + m], inv);
                {
                    let save = aq[r];
                    aq[r] = 0.0;
                    let cnt = wide::nonzeros(&aq[..m], &mut nzi, &mut nzw);
                    aq[r] = save;
                    let (pre, rest) = self.binv.split_at_mut(r * m);
                    let (rrow, post) = rest.split_at_mut(m);
                    let row_ptr = |i: usize, pre: &mut [f64], post: &mut [f64]| -> *mut f64 {
                        if i < r { pre[i * m..i * m + m].as_mut_ptr() } else { post[(i - r - 1) * m..(i - r) * m].as_mut_ptr() }
                    };
                    if sparse_pivot {
                        if let Some(masks) = sparse_pivot_masks(rrow, cnt) {
                            if sparse_pivot_rows(rrow, (&nzi[..cnt], &nzw[..cnt]), masks, |i| {
                                row_ptr(i, pre, post)
                            }) {
                                continue;
                            }
                        }
                    }
                    let mut p = 0;
                    while p + 4 <= cnt {
                        let rp = [
                            row_ptr(nzi[p], pre, post),
                            row_ptr(nzi[p + 1], pre, post),
                            row_ptr(nzi[p + 2], pre, post),
                            row_ptr(nzi[p + 3], pre, post),
                        ];
                        unsafe { wide::axpy4_sub(rp, rrow, [nzw[p], nzw[p + 1], nzw[p + 2], nzw[p + 3]]) };
                        p += 4;
                    }
                    while p < cnt {
                        let i = nzi[p];
                        let row = if i < r { &mut pre[i * m..i * m + m] } else { &mut post[(i - r - 1) * m..(i - r) * m] };
                        wide::axpy::<true>(row, rrow, nzw[p]);
                        p += 1;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn min_pos(c: &[(f64, usize)], start: usize) -> usize {
        let n = c.len();
        let (mut bv, mut bj) = c[start];
        let mut bp = start;
        let s = start + 1;
        let len = n - s;
        let m8 = s + (len - len % 8);
        let mut p = s;
        unsafe {
            while p < m8 {
                for q in 0..8 {
                    let (v, j) = *c.get_unchecked(p + q);
                    let take = (v < bv) | ((v == bv) & (j < bj));
                    bv = if take { v } else { bv };
                    bj = if take { j } else { bj };
                    bp = if take { p + q } else { bp };
                }
                p += 8;
            }
            let rem = n - m8;
            if rem > 0 {
                let last = rem - 1;
                for q in 0..7usize {
                    let pp = m8 + if q < last { q } else { last };
                    let (v, j) = *c.get_unchecked(pp);
                    let take = (q < rem) & ((v < bv) | ((v == bv) & (j < bj)));
                    bv = if take { v } else { bv };
                    bj = if take { j } else { bj };
                    bp = if take { pp } else { bp };
                }
            }
        }
        bp
    }
}

mod block_simplex {
    const EPS: f64 = 1e-9;

    pub fn solve_max(
        n: usize,
        m: usize,
        c: &[f64],
        lo: &[f64],
        hi: &[f64],
        a: &[f64],
        b: &[f64],
        max_pivots: usize,
        tab: &mut Vec<f64>,
        duals: &mut Vec<f64>,
    ) -> Option<Vec<f64>> {
        duals.clear();
        duals.resize(m, 0.0);
        if n == 0 {
            return Some(Vec::new());
        }
        let width = n + m;
        let rhs = width;
        let ncols = width + 1;
        tab.clear();
        tab.resize(ncols * (m + 1), 0.0);
        let mut span = vec![0.0f64; width];
        for j in 0..n {
            span[j] = (hi[j] - lo[j]).max(0.0);
        }
        for j in n..width {
            span[j] = f64::INFINITY;
        }

        for i in 0..m {
            let base = i * ncols;
            let mut bi = b[i];
            let row = &a[i * n..i * n + n];
            for j in 0..n {
                tab[base + j] = row[j];
                bi -= row[j] * lo[j];
            }
            tab[base + n + i] = 1.0;
            if bi < -1e-6 {
                return None;
            }
            tab[base + rhs] = bi.max(0.0);
        }
        let obj = m * ncols;
        for j in 0..n {
            tab[obj + j] = -c[j];
        }

        let mut basis: Vec<usize> = (n..n + m).collect();
        let mut row_of: Vec<i64> = vec![-1; width];
        for i in 0..m {
            row_of[n + i] = i as i64;
        }
        let mut neg = vec![false; width];
        let mut prow = vec![0.0f64; ncols];
        let mut pivots = 0usize;
        while pivots < max_pivots {
            let mut enter: Option<usize> = None;
            {
                let mut best = -EPS;
                for j in 0..width {
                    if row_of[j] >= 0 {
                        continue;
                    }
                    let v = tab[obj + j];
                    if v < best {
                        best = v;
                        enter = Some(j);
                    }
                }
            }
            let j = match enter {
                Some(j) => j,
                None => break,
            };
            pivots += 1;

            let mut t_max = span[j];
            let mut leave_row: i64 = -1;
            let mut leave_hits_upper = false;
            for i in 0..m {
                let base = i * ncols;
                let t_ij = tab[base + j];
                if t_ij > EPS {
                    let lim = tab[base + rhs] / t_ij;
                    if lim < t_max - 1e-12 {
                        t_max = lim;
                        leave_row = i as i64;
                        leave_hits_upper = false;
                    }
                } else if t_ij < -EPS {
                    let sp = span[basis[i]];
                    if sp.is_finite() {
                        let lim = (sp - tab[base + rhs]) / (-t_ij);
                        if lim < t_max - 1e-12 {
                            t_max = lim;
                            leave_row = i as i64;
                            leave_hits_upper = true;
                        }
                    }
                }
            }
            if !t_max.is_finite() || t_max < -1e-7 {
                return None;
            }
            let t_max = t_max.max(0.0);

            if leave_row < 0 {
                for i in 0..=m {
                    let base = i * ncols;
                    tab[base + rhs] -= tab[base + j] * t_max;
                    tab[base + j] = -tab[base + j];
                }
                neg[j] = !neg[j];
                continue;
            }

            let lr = leave_row as usize;
            let k = basis[lr];
            if leave_hits_upper {
                let spk = span[k];
                if !spk.is_finite() {
                    return None;
                }
                for i in 0..=m {
                    let base = i * ncols;
                    tab[base + rhs] -= tab[base + k] * spk;
                    tab[base + k] = -tab[base + k];
                }
                neg[k] = !neg[k];
            }
            let pbase = lr * ncols;
            let piv = tab[pbase + j];
            if piv.abs() < 1e-10 {
                return None;
            }
            let inv = 1.0 / piv;
            for kk in 0..ncols {
                tab[pbase + kk] *= inv;
            }
            prow.copy_from_slice(&tab[pbase..pbase + ncols]);
            for i in 0..=m {
                if i == lr {
                    continue;
                }
                let base = i * ncols;
                let f = tab[base + j];
                if f.abs() > 1e-14 {
                    let dst = &mut tab[base..base + ncols];
                    for kk in 0..ncols {
                        dst[kk] -= f * prow[kk];
                    }
                }
            }
            row_of[k] = -1;
            basis[lr] = j;
            row_of[j] = lr as i64;
        }
        if pivots >= max_pivots {
            return None;
        }

        for i in 0..m {
            duals[i] = tab[obj + n + i];
        }
        let mut x = vec![0.0f64; n];
        for j in 0..n {
            if row_of[j] >= 0 {
                let r = row_of[j] as usize;
                let v = tab[r * ncols + rhs].max(0.0).min(span[j].max(0.0));
                x[j] = if neg[j] { hi[j] - v } else { lo[j] + v };
            } else {
                x[j] = if neg[j] { hi[j] } else { lo[j] };
            }
        }
        Some(x)
    }
}

fn block_plan_action(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    coupling_prems: &[Vec<f64>],
    hp: &Hyperparameters,
    pt: Option<&[Vec<f64>]>,
    pt_raw: Option<&[Vec<f64>]>,
    t: usize,
    n_steps: usize,
) -> Option<Vec<f64>> {
    let w_head = hp.blk_w.max(1);
    let w_tail = if hp.blk_w_tail == 0 { w_head } else { hp.blk_w_tail.max(1) };
    let head_end = if hp.blk_head_pct >= 100 {
        n_steps
    } else {
        let raw = n_steps * hp.blk_head_pct / 100;
        (raw / w_head) * w_head
    };
    let (w, tile_base) = if t < head_end { (w_head, 0usize) } else { (w_tail, head_end) };
    let need_new = {
        let guard = block_lp_slot().lock().unwrap();
        match &*guard {
            Some(bp) => t < bp.start_t || t >= bp.end_t,
            None => true,
        }
    };
    if need_new {
        let start_t = tile_base + ((t - tile_base) / w) * w;
        let end_t = (start_t + w).min(n_steps).min(if t < head_end { head_end.max(start_t + 1) } else { n_steps });
        if hp.blk_duty > 1 && ((start_t - tile_base) / w) % hp.blk_duty != 0 {
            *block_lp_slot().lock().unwrap() =
                Some(BlockPlan { start_t, end_t, actions: Vec::new() });
            return None;
        }
        let actions = solve_block_lp(
            challenge, state, dps, sens, coupling_prems, hp, pt, pt_raw, start_t, end_t,
        )
        .unwrap_or_default();
        *block_lp_slot().lock().unwrap() = Some(BlockPlan { start_t, end_t, actions });
    }
    let guard = block_lp_slot().lock().unwrap();
    let bp = guard.as_ref()?;
    if bp.actions.is_empty() || t < bp.start_t || t >= bp.end_t {
        return None;
    }
    let mut cand = bp.actions[t - bp.start_t].clone();
    drop(guard);
    clamp_to_bounds(&mut cand, &state.action_bounds);
    if is_flow_feasible(challenge, state, &cand) {
        Some(cand)
    } else {
        None
    }
}

const INLINE_TERM_SEGMENTS: usize = 8;

#[derive(Clone,Copy)]
struct StoredCash {curve:super::expert_value::StopCurve,low:f64,span:f64,initial_value:f64,weight:f64}
#[derive(Clone,Copy)]
struct PortfolioBid<'a> {queue:Option<QueueBid<'a>>,stop:Option<StoredCash>}
#[inline(always)]
fn queue_term_value(
    dp: &BatteryDP, end_t: usize, stock: f64, initial: f64, bid: Option<PortfolioBid<'_>>,
) -> f64 {
    let value = dp_eval_future(dp, end_t, stock);
    let Some(bid)=bid else {return value;};
    let mut value=value;
    if let Some(st)=bid.stop {
        let a=(initial-st.low)/st.span-0.5;
        let b=(stock-st.low)/st.span-0.5;
        let marginal=st.span*st.curve.integral(a,b);
        // Keep the additive level of this particular DP row.
        value+=st.weight*(marginal-(value-st.initial_value));
    }
    value+bid.queue.map_or(0.0,|queue|queue.change(stock-initial))
}

#[derive(Default)]
struct InlineTermValue {
    up_w: [f64; INLINE_TERM_SEGMENTS],
    up_s: [f64; INLINE_TERM_SEGMENTS],
    dn_w: [f64; INLINE_TERM_SEGMENTS],
    dn_s: [f64; INLINE_TERM_SEGMENTS],
}

fn bid_bend(dp: &BatteryDP, t: usize, lo: f64, hi: f64, fallback: f64) -> f64 {
    if hi <= lo + 1e-9 || dp.use_shift || dp.levels < 3 || dp.soc_step_inv <= 0.0 {
        return fallback;
    }
    let left = dp_eval_future(dp, t, lo);
    let right = dp_eval_future(dp, t, hi);
    let chord = (right - left) / (hi - lo);
    let first = ((lo - dp.soc_lo) * dp.soc_step_inv).ceil().max(1.0) as usize;
    let last = (((hi - dp.soc_lo) * dp.soc_step_inv).floor() as usize).min(dp.levels - 2);
    let mut best = fallback;
    let mut gap = dp_eval_future(dp, t, fallback) - left - (fallback - lo) * chord;
    let tolerance = 1e-10 * (1.0 + left.abs().max(right.abs()));
    for index in first..=last {
        let stock = dp.soc_lo + index as f64 / dp.soc_step_inv;
        let gain = dp.values[t][index] - left - (stock - lo) * chord;
        if gain > gap + tolerance && stock > lo + 1e-9 && stock < hi - 1e-9 {
            gap = gain;
            best = stock;
        }
    }
    best
}

fn build_inline_term_value(
    dp: &BatteryDP, end_t: usize, soc0: f64, e_lo: f64, e_hi: f64, cap: usize,
    bid: Option<PortfolioBid<'_>>, sale_ceiling: Option<f64>, split_bids: bool,
) -> InlineTermValue {
    let mut value = InlineTermValue::default();
    if cap == 0 || e_hi <= e_lo + 1e-12 {
        return value;
    }
    // Above the sale ceiling no additional starting energy can be sold before expiry.
    // Move the midpoint only when this physical bend increases area under the DP bid.
    let split = sale_ceiling.and_then(|cut| {
        let (lo, hi, middle, index) = if cut < soc0 {
            (e_lo, soc0, soc0 - (soc0 - e_lo) * 0.5, 1)
        } else {
            (soc0, e_hi, soc0 + (e_hi - soc0) * 0.5, 3)
        };
        if cut <= lo + 1e-12 || cut >= hi - 1e-12 {
            return None;
        }
        let v_low = dp_eval_future(dp, end_t, lo);
        let v_high = dp_eval_future(dp, end_t, hi);
        let v_cut = dp_eval_future(dp, end_t, cut);
        let v_mid = dp_eval_future(dp, end_t, middle);
        let gain = (v_cut - v_mid) - (cut - middle) * (v_high - v_low) / (hi - lo);
        (gain > 1e-10 * (1.0 + v_low.abs().max(v_high.abs()))).then_some((index, cut))
    });
    let mut hull = [(0.0f64, 0.0f64); 2 * INLINE_TERM_SEGMENTS + 1];
    let mut len = 0usize;
    for i in 0..=2 * cap {
        let x = if let Some((_, cut)) = split.filter(|(index, _)| *index == i) {
            cut
        } else if i < cap {
            soc0 - (soc0 - e_lo) * ((cap - i) as f64) / (cap as f64)
        } else if i == cap {
            soc0
        } else {
            soc0 + (e_hi - soc0) * ((i - cap) as f64) / (cap as f64)
        };
        let x = match i {
            1 if split_bids && bid.is_none() => bid_bend(dp, end_t, e_lo, soc0, x),
            3 if split_bids && bid.is_none() => bid_bend(dp, end_t, soc0, e_hi, x),
            _ => x,
        };
        if len > 0 && x <= hull[len - 1].0 + 1e-12 {
            continue;
        }
        let v = queue_term_value(dp, end_t, x, soc0, bid);
        while len >= 2 {
            let (xa, va) = hull[len - 2];
            let (xb, vb) = hull[len - 1];
            let first = (vb - va) / (xb - xa);
            let second = (v - vb) / (x - xb);
            if second >= first - 1e-12 {
                len -= 1;
            } else {
                break;
            }
        }
        hull[len] = (x, v);
        len += 1;
    }
    let mut up = 0usize;
    let mut down = [(0.0f64, 0.0f64); 2 * INLINE_TERM_SEGMENTS];
    let mut dn = 0usize;
    for pair in hull[..len].windows(2) {
        let [(xa, va), (xb, vb)] = [pair[0], pair[1]];
        let slope = (vb - va) / (xb - xa);
        let lo_part = xa.max(e_lo);
        let hi_part = xb.min(e_hi);
        if hi_part <= lo_part + 1e-12 {
            continue;
        }
        let (d_lo, d_hi) = (lo_part.min(soc0), hi_part.min(soc0));
        if d_hi > d_lo + 1e-12 {
            down[dn] = (d_hi - d_lo, slope);
            dn += 1;
        }
        let (u_lo, u_hi) = (lo_part.max(soc0), hi_part.max(soc0));
        if u_hi > u_lo + 1e-12 && up < cap {
            value.up_w[up] = u_hi - u_lo;
            value.up_s[up] = slope;
            up += 1;
        }
    }
    for (i, &(width, slope)) in down[..dn].iter().rev().take(cap).enumerate() {
        value.dn_w[i] = width;
        value.dn_s[i] = slope;
    }
    value
}

struct TermValue {
    up_w: Vec<f64>,
    up_s: Vec<f64>,
    dn_w: Vec<f64>,
    dn_s: Vec<f64>,
}

fn build_term_value(
    dp: &BatteryDP,
    end_t: usize,
    soc0: f64,
    e_lo: f64,
    e_hi: f64,
    cap: usize,
    bid: Option<PortfolioBid<'_>>,
) -> TermValue {
    let mut tv = TermValue {
        up_w: vec![0.0; cap],
        up_s: vec![0.0; cap],
        dn_w: vec![0.0; cap],
        dn_s: vec![0.0; cap],
    };
    if cap == 0 || e_hi <= e_lo + 1e-12 {
        return tv;
    }
    let mut e: Vec<f64> = Vec::with_capacity(2 * cap + 1);
    for k in (1..=cap).rev() {
        e.push(soc0 - (soc0 - e_lo) * (k as f64) / (cap as f64));
    }
    e.push(soc0);
    for k in 1..=cap {
        e.push(soc0 + (e_hi - soc0) * (k as f64) / (cap as f64));
    }
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(e.len());
    for &x in e.iter() {
        if let Some(&(px, _)) = pts.last() {
            if x <= px + 1e-12 {
                continue;
            }
        }
        pts.push((x, queue_term_value(dp, end_t, x, soc0, bid)));
    }
    if pts.len() < 2 {
        return tv;
    }
    let mut hull: Vec<usize> = Vec::with_capacity(pts.len());
    for k in 0..pts.len() {
        while hull.len() >= 2 {
            let i1 = hull[hull.len() - 1];
            let i0 = hull[hull.len() - 2];
            let s1 = (pts[i1].1 - pts[i0].1) / (pts[i1].0 - pts[i0].0);
            let s2 = (pts[k].1 - pts[i1].1) / (pts[k].0 - pts[i1].0);
            if s2 >= s1 - 1e-12 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(k);
    }
    let mut ups: Vec<(f64, f64)> = Vec::new();
    let mut dns: Vec<(f64, f64)> = Vec::new();
    for j in 1..hull.len() {
        let (xa, va) = pts[hull[j - 1]];
        let (xb, vb) = pts[hull[j]];
        let slope = (vb - va) / (xb - xa);
        let lo_part = xa.max(e_lo);
        let hi_part = xb.min(e_hi);
        if hi_part <= lo_part + 1e-12 {
            continue;
        }
        let d_lo = lo_part.min(soc0);
        let d_hi = hi_part.min(soc0);
        if d_hi > d_lo + 1e-12 {
            dns.push((d_hi - d_lo, slope));
        }
        let u_lo = lo_part.max(soc0);
        let u_hi = hi_part.max(soc0);
        if u_hi > u_lo + 1e-12 {
            ups.push((u_hi - u_lo, slope));
        }
    }
    dns.reverse();
    for (k, &(wd, sl)) in ups.iter().take(cap).enumerate() {
        tv.up_w[k] = wd;
        tv.up_s[k] = sl;
    }
    for (k, &(wd, sl)) in dns.iter().take(cap).enumerate() {
        tv.dn_w[k] = wd;
        tv.dn_s[k] = sl;
    }
    tv
}

fn solve_block_lp(
    challenge: &Challenge,
    state: &State,
    dps: &[BatteryDP],
    sens: &[Vec<f64>],
    coupling_prems: &[Vec<f64>],
    hp: &Hyperparameters,
    pt: Option<&[Vec<f64>]>,
    pt_raw: Option<&[Vec<f64>]>,
    start_t: usize,
    end_t: usize,
) -> Option<Vec<Vec<f64>>> {
    let num_b = challenge.num_batteries;
    let w = end_t.saturating_sub(start_t);
    if w == 0 || num_b == 0 {
        return None;
    }
    let n_lines = sens.len();
    let c_idx = |b: usize, t: usize| -> usize { b * w + t };
    let d_idx = |b: usize, t: usize| -> usize { num_b * w + b * w + t };
    let n_flex = 2 * num_b * w;

    let mut term: Vec<Option<TermValue>> = Vec::with_capacity(num_b);
    let mut lin_slope: Vec<f64> = vec![f64::NAN; num_b];
    let mut slot_of: Vec<usize> = vec![usize::MAX; num_b];
    let mut hi_flex: Vec<f64> = vec![0.0f64; n_flex];
    let mut n_slots = 0usize;
    for b in 0..num_b {
        let battery = &challenge.batteries[b];
        let soc0 = state.socs[b];
        let mut max_chg = 0.0f64;
        let mut max_dis = 0.0f64;
        for t in 0..w {
            let (c_hi, d_hi) = if t == 0 {
                let (u_min, u_max) = state.action_bounds[b];
                ((-u_min).max(0.0), u_max.max(0.0))
            } else {
                (battery.power_charge_mw.max(0.0), battery.power_discharge_mw.max(0.0))
            };
            hi_flex[c_idx(b, t)] = c_hi;
            hi_flex[d_idx(b, t)] = d_hi;
            max_chg += ETA_CHARGE * DELTA_T * c_hi;
            max_dis += (DELTA_T / ETA_DISCHARGE) * d_hi;
        }
        let trust0 = hp.blk_trust.clamp(0.0, 1.0);
        let e_lo = (soc0 - trust0 * max_dis).max(battery.soc_min_mwh);
        let e_hi = (soc0 + trust0 * max_chg).min(battery.soc_max_mwh);
        if hp.blk_term_k == 0 {
            term.push(None);
            continue;
        }
        let tv = build_term_value(&dps[b], end_t, soc0, e_lo, e_hi, hp.blk_term_k, None);
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        let mut n_pos = 0usize;
        let mut has_up = false;
        let mut has_dn = false;
        let mut span_e = 0.0f64;
        let mut span_v = 0.0f64;
        for k in 0..hp.blk_term_k {
            if tv.up_w[k] > 0.0 {
                s_min = s_min.min(tv.up_s[k]);
                s_max = s_max.max(tv.up_s[k]);
                span_e += tv.up_w[k];
                span_v += tv.up_w[k] * tv.up_s[k];
                has_up = true;
                n_pos += 1;
            }
            if tv.dn_w[k] > 0.0 {
                s_min = s_min.min(tv.dn_s[k]);
                s_max = s_max.max(tv.dn_s[k]);
                span_e += tv.dn_w[k];
                span_v += tv.dn_w[k] * tv.dn_s[k];
                has_dn = true;
                n_pos += 1;
            }
        }
        let _ = n_pos;
        let curved =
            !(has_up && has_dn && s_max.is_finite() && (s_max - s_min) <= hp.blk_curv_tol);
        if curved {
            slot_of[b] = n_slots;
            n_slots += 1;
            term.push(Some(tv));
        } else {
            lin_slope[b] = if span_e > 1e-12 { span_v / span_e } else { f64::NAN };
            term.push(None);
        }
    }
    let kseg = if n_slots > 0 { hp.blk_term_k } else { 0 };
    let up_idx = |slot: usize, k: usize| -> usize { n_flex + slot * kseg + k };
    let dn_idx = |slot: usize, k: usize| -> usize { n_flex + n_slots * kseg + slot * kseg + k };
    let n_vars = n_flex + 2 * n_slots * kseg;

    let lo = vec![0.0f64; n_vars];
    let mut hi = vec![0.0f64; n_vars];
    let mut c_obj = vec![0.0f64; n_vars];

    let term_t = end_t.saturating_sub(1).min(challenge.num_steps.saturating_sub(1));
    let prem_w = hp.blk_prem;

    let mut struct_rows: Vec<f64> = Vec::new();
    let mut struct_rhs: Vec<f64> = Vec::new();
    let mut n_struct = 0usize;
    let soc_key = |b: usize, t_end: usize, up: bool| -> usize { ((b * w + (t_end - 1)) * 2) + up as usize };
    let mut soc_elig = vec![false; 2 * num_b * w];
    let mut soc_in = vec![false; 2 * num_b * w];
    let mut soc_active: Vec<(usize, usize, bool)> = Vec::new();
    let mut head_up = vec![0.0f64; num_b];
    let mut head_dn = vec![0.0f64; num_b];

    for b in 0..num_b {
        let battery = &challenge.batteries[b];
        let node = battery.node;
        let soc0 = state.socs[b];

        for t in 0..w {
            let tau = start_t + t;
            let (c_hi, d_hi) = if t == 0 {
                let (u_min, u_max) = state.action_bounds[b];
                ((-u_min).max(0.0), u_max.max(0.0))
            } else {
                (battery.power_charge_mw.max(0.0), battery.power_discharge_mw.max(0.0))
            };
            hi[c_idx(b, t)] = c_hi;
            hi[d_idx(b, t)] = d_hi;

            let mut price = match hp.blk_px_mode {
                0 => plan_price(challenge, pt, tau, node),
                1 => {
                    if t == 0 {
                        state.rt_prices[node]
                    } else {
                        plan_price(challenge, pt, tau, node)
                    }
                }
                _ => {
                    if t == 0 {
                        state.rt_prices[node]
                    } else {
                        plan_price(challenge, pt_raw.or(pt), tau, node)
                    }
                }
            };
            if prem_w != 0.0 {
                price += prem_w
                    * coupling_prems.get(tau).and_then(|row| row.get(b)).copied().unwrap_or(0.0);
            }
            c_obj[c_idx(b, t)] = -(price + KAPPA_TX) * DELTA_T;
            c_obj[d_idx(b, t)] = (price - KAPPA_TX) * DELTA_T;
        }

        let max_charge_total: f64 = (0..w).map(|t| ETA_CHARGE * DELTA_T * hi[c_idx(b, t)]).sum();
        let max_discharge_total: f64 =
            (0..w).map(|t| (DELTA_T / ETA_DISCHARGE) * hi[d_idx(b, t)]).sum();

        match &term[b] {
            Some(tv) => {
                let slot = slot_of[b];
                for k in 0..kseg {
                    hi[up_idx(slot, k)] = tv.up_w[k];
                    c_obj[up_idx(slot, k)] = tv.up_s[k].max(0.0);
                    hi[dn_idx(slot, k)] = tv.dn_w[k];
                    c_obj[dn_idx(slot, k)] = -tv.dn_s[k].max(0.0);
                }
                let base = n_struct * n_vars;
                struct_rows.resize(base + n_vars, 0.0);
                {
                    let row = &mut struct_rows[base..base + n_vars];
                    for k in 0..kseg {
                        row[up_idx(slot, k)] = 1.0;
                        row[dn_idx(slot, k)] = -1.0;
                    }
                    for t in 0..w {
                        row[c_idx(b, t)] = -ETA_CHARGE * DELTA_T;
                        row[d_idx(b, t)] = DELTA_T / ETA_DISCHARGE;
                    }
                }
                struct_rhs.push(0.0);
                n_struct += 1;
            }
            None => {
                let v_b = if lin_slope[b].is_finite() {
                    lin_slope[b]
                } else {
                    dv_dsoc(&dps[b], term_t, soc0)
                };
                for t in 0..w {
                    c_obj[c_idx(b, t)] += v_b * ETA_CHARGE * DELTA_T;
                    c_obj[d_idx(b, t)] -= v_b * (DELTA_T / ETA_DISCHARGE);
                }
            }
        }

        let headroom_up = battery.soc_max_mwh - soc0;
        let headroom_down = soc0 - battery.soc_min_mwh;
        head_up[b] = headroom_up.max(0.0);
        head_dn[b] = headroom_down.max(0.0);
        let lazy = hp.blk_soc_lazy != 0;
        if max_charge_total > headroom_up + 1e-9 {
            let mut cap = 0.0f64;
            for t_end in 1..=w {
                cap += ETA_CHARGE * DELTA_T * hi[c_idx(b, t_end - 1)];
                if cap <= headroom_up + 1e-9 {
                    continue;
                }
                if lazy {
                    soc_elig[soc_key(b, t_end, true)] = true;
                    continue;
                }
                let base = n_struct * n_vars;
                struct_rows.resize(base + n_vars, 0.0);
                {
                    let row = &mut struct_rows[base..base + n_vars];
                    for t in 0..t_end {
                        row[c_idx(b, t)] = ETA_CHARGE * DELTA_T;
                        row[d_idx(b, t)] = -(DELTA_T / ETA_DISCHARGE);
                    }
                }
                struct_rhs.push(headroom_up.max(0.0));
                n_struct += 1;
            }
        }
        if max_discharge_total > headroom_down + 1e-9 {
            let mut cap = 0.0f64;
            for t_end in 1..=w {
                cap += (DELTA_T / ETA_DISCHARGE) * hi[d_idx(b, t_end - 1)];
                if cap <= headroom_down + 1e-9 {
                    continue;
                }
                if lazy {
                    soc_elig[soc_key(b, t_end, false)] = true;
                    continue;
                }
                let base = n_struct * n_vars;
                struct_rows.resize(base + n_vars, 0.0);
                {
                    let row = &mut struct_rows[base..base + n_vars];
                    for t in 0..t_end {
                        row[d_idx(b, t)] = DELTA_T / ETA_DISCHARGE;
                        row[c_idx(b, t)] = -(ETA_CHARGE * DELTA_T);
                    }
                }
                struct_rhs.push(headroom_down.max(0.0));
                n_struct += 1;
            }
        }
    }

    let margin = hp.blk_flow_margin;
    let mut exo_flow: Vec<Vec<f64>> = Vec::with_capacity(w);
    for t in 0..w {
        let tau = start_t + t;
        if tau < challenge.exogenous_injections.len() {
            exo_flow.push(super::grid_inputs::row(challenge,tau));
        } else {
            exo_flow.push(vec![0.0f64; n_lines]);
        }
    }
    let mut reach = vec![0.0f64; n_lines];
    for l in 0..n_lines {
        let mut r = 0.0f64;
        for b in 0..num_b {
            let s = sens[l][b].abs();
            if s <= 1e-12 {
                continue;
            }
            let pmax = challenge.batteries[b]
                .power_charge_mw
                .max(challenge.batteries[b].power_discharge_mw);
            r += s * pmax;
        }
        reach[l] = r;
    }

    let key = |l: usize, t: usize, up: bool| -> usize { (l * w + t) * 2 + up as usize };
    let mut in_active = vec![false; 2 * n_lines * w];
    let mut active: Vec<(usize, usize, bool)> = Vec::new();
    let row_cap = hp.blk_row_cap;

    let bound_of = |l: usize, t: usize, up: bool| -> f64 {
        let limit = challenge.network.flow_limits[l];
        let e = exo_flow[t].get(l).copied().unwrap_or(0.0);
        if up {
            (limit - e - margin).max(0.0)
        } else {
            (limit + e - margin).max(0.0)
        }
    };

    let epoch: u32 = {
        let mut e = hot_epoch().lock().unwrap();
        *e = e.saturating_add(1);
        *e
    };
    {
        let hot = hot_lines().lock().unwrap();
        let mem = hp.blk_hot_mem;
        let mut cand: Vec<(u32, usize, bool)> = Vec::new();
        for l in 0..n_lines {
            if reach[l] <= 1e-9 || challenge.network.flow_limits[l] <= 1e-6 {
                continue;
            }
            for &up in &[true, false] {
                let hk = l * 2 + up as usize;
                let last = hot.get(hk).copied().unwrap_or(0);
                if last == 0 {
                    continue;
                }
                if mem > 0 && epoch.saturating_sub(last) as usize >= mem {
                    continue;
                }
                cand.push((last, l, up));
            }
        }
        cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        'seed: for &(_, l, up) in cand.iter() {
            for t in 0..w {
                if active.len() >= row_cap {
                    break 'seed;
                }
                in_active[key(l, t, up)] = true;
                active.push((l, t, up));
            }
        }
    }

    let mut duals: Vec<f64> = Vec::new();
    let mut x: Vec<f64> = Vec::new();
    let mut ok = false;
    let n_add = hp.blk_add_cap.max(1);
    let mut rows: Vec<f64> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();
    let mut tab: Vec<f64> = Vec::new();
    let mut m = 0usize;
    for _round in 0..hp.blk_lazy_rounds.max(1) {
        rows.truncate(n_struct * n_vars);
        rhs.truncate(n_struct);
        if rows.len() < n_struct * n_vars {
            rows.extend_from_slice(&struct_rows[rows.len()..n_struct * n_vars]);
            rhs.extend_from_slice(&struct_rhs[rhs.len()..n_struct]);
        }
        m = n_struct;
        for &(b, t_end, up) in soc_active.iter() {
            let base = m * n_vars;
            if rows.len() < base + n_vars {
                rows.resize(base + n_vars, 0.0);
            }
            {
                let row = &mut rows[base..base + n_vars];
                for v in row.iter_mut() {
                    *v = 0.0;
                }
                let sgn = if up { 1.0 } else { -1.0 };
                for t in 0..t_end {
                    row[c_idx(b, t)] = sgn * ETA_CHARGE * DELTA_T;
                    row[d_idx(b, t)] = -sgn * (DELTA_T / ETA_DISCHARGE);
                }
            }
            rhs.push(if up { head_up[b] } else { head_dn[b] });
            m += 1;
        }
        for &(l, t, up) in active.iter() {
            let base = m * n_vars;
            if rows.len() < base + n_vars {
                rows.resize(base + n_vars, 0.0);
            }
            {
                let row = &mut rows[base..base + n_vars];
                for v in row.iter_mut() {
                    *v = 0.0;
                }
                let sgn = if up { 1.0 } else { -1.0 };
                for b in 0..num_b {
                    let sv = sens[l][b];
                    if sv.abs() <= 1e-12 {
                        continue;
                    }
                    row[d_idx(b, t)] += sgn * sv;
                    row[c_idx(b, t)] -= sgn * sv;
                }
            }
            rhs.push(bound_of(l, t, up));
            m += 1;
        }
        let sol = block_simplex::solve_max(
            n_vars,
            m,
            &c_obj,
            &lo,
            &hi,
            &rows,
            &rhs,
            hp.blk_pivot_budget,
            &mut tab,
            &mut duals,
        )?;

        let mut viol: Vec<(f64, usize, usize, bool)> = Vec::new();
        let mut tight: Vec<(usize, usize, bool)> = Vec::new();
        let mut u = vec![0.0f64; num_b];
        for t in 0..w {
            for b in 0..num_b {
                u[b] = sol[d_idx(b, t)] - sol[c_idx(b, t)];
            }
            for l in 0..n_lines {
                if challenge.network.flow_limits[l] <= 1e-6 || reach[l] <= 1e-9 {
                    continue;
                }
                let f = super::kernels::dot_skip_small(&sens[l][..num_b], &u[..num_b], 1e-12);
                for &up in &[true, false] {
                    let lhs = if up { f } else { -f };
                    let bnd = bound_of(l, t, up);
                    if lhs > bnd + 1e-7 {
                        if !in_active[key(l, t, up)] {
                            viol.push((lhs - bnd, l, t, up));
                        }
                        tight.push((l, t, up));
                    } else if in_active[key(l, t, up)] && lhs > bnd - hp.blk_drop_tol {
                        tight.push((l, t, up));
                    }
                }
            }
        }
        let mut soc_viol = 0usize;
        {
            for b in 0..num_b {
                let mut e = 0.0f64;
                for t_end in 1..=w {
                    e += ETA_CHARGE * DELTA_T * sol[c_idx(b, t_end - 1)]
                        - (DELTA_T / ETA_DISCHARGE) * sol[d_idx(b, t_end - 1)];
                    let ku = soc_key(b, t_end, true);
                    if e > head_up[b] + 1e-7 && soc_elig[ku] && !soc_in[ku] {
                        soc_in[ku] = true;
                        soc_active.push((b, t_end, true));
                        soc_viol += 1;
                    }
                    let kd = soc_key(b, t_end, false);
                    if -e > head_dn[b] + 1e-7 && soc_elig[kd] && !soc_in[kd] {
                        soc_in[kd] = true;
                        soc_active.push((b, t_end, false));
                        soc_viol += 1;
                    }
                }
            }
        }
        if viol.is_empty() && soc_viol == 0 {
            let mut hot = hot_lines().lock().unwrap();
            if hot.len() < 2 * n_lines {
                hot.resize(2 * n_lines, 0);
            }
            for &(l, _, up) in tight.iter() {
                hot[l * 2 + up as usize] = epoch;
            }
            drop(hot);
            x = sol;
            ok = true;
            break;
        }

        for &(l, t, up) in active.iter() {
            in_active[key(l, t, up)] = false;
        }
        active.clear();
        for &(l, t, up) in tight.iter() {
            if !in_active[key(l, t, up)] && active.len() < row_cap {
                in_active[key(l, t, up)] = true;
                active.push((l, t, up));
            }
        }
        viol.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal));
        let mut added = 0usize;
        for &(_, l, t, up) in viol.iter() {
            if added >= n_add || active.len() >= row_cap {
                break;
            }
            if !in_active[key(l, t, up)] {
                in_active[key(l, t, up)] = true;
                active.push((l, t, up));
                added += 1;
            }
        }
        x = sol;
    }
    if !ok {
        return None;
    }

    for j in 0..n_vars {
        if x[j] < lo[j] - 1e-5 || x[j] > hi[j] + 1e-5 {
            return None;
        }
    }
    for i in 0..m {
        let row = &rows[i * n_vars..i * n_vars + n_vars];
        let lhs: f64 = (0..n_vars).map(|j| row[j] * x[j]).sum();
        if lhs > rhs[i] + 1e-4 {
            return None;
        }
    }

    let mut actions = vec![vec![0.0f64; num_b]; w];
    for b in 0..num_b {
        for t in 0..w {
            actions[t][b] = x[d_idx(b, t)] - x[c_idx(b, t)];
        }
    }
    Some(actions)
}

#[inline(always)]
fn lp67_note(_metric: usize, _value: usize) {}

#[inline(always)]
fn block_note(_metric: usize, _count: usize) {}

#[inline(always)]
fn sp69_note(_metric: usize, _n: usize) {}
#[inline(always)]
fn sp69_guard(_metric: usize) {}

#[inline(always)]
fn pg_note(_metric:usize,_units:usize) {}
#[inline(always)]
fn pg_guard(_metric:usize) {}

#[inline(always)]
fn f74_note(_metric: usize, _count: usize) {}
#[inline(always)]
fn f74_guard(_metric: usize) {}


fn cash_cap_input(ch:&Challenge,st:&State,dps:&[BatteryDP],discount:Option<&[f64;100]>)->([f64;16],Vec<[f64;4]>) {
    let t=st.time_step;let h=ch.num_steps;let mut fleet=[0.;9];let mut sum=0.;let mut local=Vec::with_capacity(ch.num_batteries);let mut mean=[0.;4];let mut mean_sq=0.;
    for (i,b) in ch.batteries.iter().enumerate(){
        let w=b.power_discharge_mw;sum+=w;
        let stock=(st.socs[i]-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh).max(1e-9);
        let da=ch.market.day_ahead_prices[t][b.node];let spot=st.rt_prices[b.node];let value=dv_dsoc(&dps[i],t,st.socs[i])-discount.map_or(0.,|x|x[i]);
        let forward=|step:usize|(1..=3).map(|k|ch.market.day_ahead_prices[(t+k*step).min(h-1)][b.node]).sum::<f64>()/3.;
        let near=forward(3);let later=forward(9);
        let obs=[stock,da,spot,value,near,later,(stock<0.15)as usize as f64,(stock>0.85)as usize as f64,(spot-da).abs()];
        for (a,x) in fleet.iter_mut().zip(obs){*a+=w*x;}
        let row=[1.,((stock-0.5)*2.4).clamp(-2.,2.),((near-da)/8.).clamp(-2.,2.),((spot-da)/12.).clamp(-2.,2.)];
        for j in 1..4{mean[j]+=w*row[j];}mean_sq+=w*(spot-da)*(spot-da);local.push(row);
    }
    for x in &mut fleet{*x/=sum.max(1.);}for x in &mut mean[1..]{*x/=sum.max(1.);}
    for row in &mut local {for j in 1..4{row[j]-=mean[j];}}
    let [soc,da,spot,mark,near,late,empty,full,shock]=fleet;let phase=(t%96)as f64/96.*std::f64::consts::TAU;
    ([1.,soc-0.5,(spot-da)/30.,(spot-mark)/30.,(near-da)/20.,(late-da)/25.,empty,full,t as f64/h as f64-0.5,phase.sin(),phase.cos(),(mean_sq/sum.max(1.)-(spot-da).powi(2)).max(0.).sqrt()/25.,(soc-0.5)*(spot-mark)/30.,shock/30.,(da-50.)/30.,if t+40>=h{1.}else{0.}],local)
}

// Fitted to paired whole-episode six-step interventions on public market distributions.
const CAUSAL_OFFERS:[([[f64;16];4],f64,f64);2]=[
([[1.3129994597547128, 5.0337629327787425, -0.5489352006639816, 0.25963802640435707, 1.1010749990550805, -0.288331290239194, -2.4958900326841023, 2.0728625089066894, 3.2564599986787126, 0.04120740736200757, -0.7738081094377561, -0.7244262755915621, -0.17223545338973176, 0.7022539759794447, -0.9063533523979552, 1.8091381233666997], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-0.4830659065040711, 0.3934619435680545, -0.7332848707049585, 1.4112591736845, 0.3592379173925317, -0.5927650943583029, 1.0437984300027605, 0.9368657133698856, -1.7171814258682363, -0.29539400964357665, 0.28787956160141454, -0.0747351131861131, 0.7381140894779561, 0.15651529342848725, 0.3794842850117264, -0.9522219472442716], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],1.3,0.45),
([[1.3129994597547128, 5.0337629327787425, -0.5489352006639816, 0.25963802640435707, 1.1010749990550805, -0.288331290239194, -2.4958900326841023, 2.0728625089066894, 3.2564599986787126, 0.04120740736200757, -0.7738081094377561, -0.7244262755915621, -0.17223545338973176, 0.7022539759794447, -0.9063533523979552, 1.8091381233666997], [-0.9401011343981154, 0.5149088587924122, 0.5317669369259624, -0.8724749178246238, 0.9530714339739353, -0.5482336940444653, 0.9657671655388521, 2.1116261457075622, -1.182597801865052, -0.975328738667155, -0.7090806569213033, 0.4643115160635376, -1.299323786043831, 0.730607954043132, 0.13105082467217696, -1.3257643450800785], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],1.3,0.45),
];



const ROLL_N:usize=13;
struct RollingCap{start:usize,len:usize,live:usize,adjust:Vec<(usize,Vec<[f64;ROLL_N]>)>}
impl RollingCap{
    fn build(c:&Challenge,s:&State,dps:&[BatteryDP],sens:&[Vec<f64>],hp:&Hyperparameters,cache:Option<&Mutex<ExogenousFlowCache>>,
             prior:&[Vec<[f64;3]>],caps:&[Vec<[f64;2]>],mode:usize,stride:usize,live_discount:Option<&[f64]>)->Option<Self>{
        let step=s.time_step;let m=c.num_batteries;let variant=hp.observed_window;let len=(match variant {3|5|6=>18,_ if mode>=3=>12,_=>7}).min(c.num_steps-step-1);
        if len<2||prior.len()<step+len+1||caps.len()!=m{return None;}
        let saved=hot_lines().lock().unwrap().clone();let saved_epoch=*hot_epoch().lock().unwrap();
        let mut probe_hp=*hp;probe_hp.step_seg_k=1;
        let mut soc=s.socs.clone();let mut response=Vec::with_capacity(len);let mut severity=vec![0.;m];
        // The forecast begins after the current auction. Propagate a provisional
        // feasible dispatch using only the currently observed nodal prices and
        // the same public continuation bids available to the real auction.
        if variant > 0 {
            if let Some(current) = solve_step_lp(c, s, dps, sens, &probe_hp, None, cache, live_discount, None, None) {
                for ((level, b), action) in soc.iter_mut().zip(&c.batteries).zip(current) {
                    *level = b.apply_action_to_soc(action, *level);
                }
            }
        }
        for j in 0..len{
            let t=step+j+1;let mut price=c.market.day_ahead_prices[t].clone();
            if matches!(variant,2|3|5) {
                // Public within-day congestion changes both spot price and available
                // transport. The prior observed pilot premium enters this forecast
                // only through the system-price component; the network is cleared again.
                for (i,b) in c.batteries.iter().enumerate() {
                    price[b.node] = c.market.day_ahead_prices[t][b.node] + 0.30 * prior[t][i][0];
                }
            }
            if mode==4||mode==6{let z=[-0.55,0.25,0.70,-0.30][j%4];for v in &mut price{*v*=1.+z*c.market.params.volatility;}}
            let st=State{time_step:t,socs:soc.clone(),action_bounds:c.batteries.iter().zip(&soc).map(|(b,x)|compute_action_bounds(b,*x)).collect(),
              rt_prices:price, exogenous_injections:c.exogenous_injections[t].clone(),total_profit:0.};
            let mut dual=Vec::new();let act=solve_step_lp(c,&st,dps,sens,&probe_hp,Some(&mut dual),cache,None,None,None);
            let Some(act)=act else {break;};if dual.len()!=m{break;}
            for i in 0..m{
                soc[i]=c.batteries[i].apply_action_to_soc(act[i],soc[i]);
                let a=prior[t][i];let b=dual[i];
                severity[i]+=((a[0]-b[0]).abs()+0.30*((a[1]-b[1]).abs()+(a[2]-b[2]).abs()))*c.batteries[i].power_discharge_mw;
            }
            response.push(dual);
        }
        *hot_lines().lock().unwrap()=saved;*hot_epoch().lock().unwrap()=saved_epoch;
        if response.len()!=len{return None;}
        let mut select=(0..m).collect::<Vec<_>>();select.sort_unstable_by(|&a,&b|severity[b].total_cmp(&severity[a]).then(a.cmp(&b)));
        select.truncate(if matches!(variant,3|5|6){40}else if mode>=5{28}else{20});let mut adjust=Vec::new();
        let sigma=c.market.params.volatility;let jp=c.market.params.jump_probability;let alpha=c.market.params.tail_index;let mean=alpha/(alpha-1.);
        let law=[(1.-1.73205*sigma,(1.-jp)/6.),(1.,(1.-jp)*2./3.),(1.+1.73205*sigma,(1.-jp)/6.),(1.+mean,jp)];
        for i in select{
            let b=&c.batteries[i];let delta=(b.soc_max_mwh-b.soc_min_mwh)/(ROLL_N-1)as f64;let lo=b.soc_min_mwh;
            let mut future=[[0.;ROLL_N];2];for k in 0..ROLL_N{let f=dp_eval_future(&dps[i],step+len+1,lo+k as f64*delta);future[0][k]=f;future[1][k]=f;}
            let mut curves=vec![[0.;ROLL_N];len];
            for j in (0..len).rev(){let t=step+j+1;let limits=caps[i][t];let mut next=[[0.;ROLL_N];2];
                let day_ahead = c.market.day_ahead_prices[t][b.node];
                let prices = [prior[t][i], response[j][i]].map(|shadow| {
                    [-shadow[1], shadow[2]].map(|side| law.map(|(multiplier, _)| {
                        (day_ahead + hp.pilot_prem_scale * shadow[0]) * multiplier
                            + hp.prem_split * hp.pilot_prem_scale * side
                    }))
                });
                for k in 0..ROLL_N{let stock=lo+k as f64*delta;let (umin,umax)=compute_action_bounds(b,stock);let (umin,umax)=(umin*limits[0],umax*limits[1]);let mut best=[[f64::NEG_INFINITY;4];2];
                    for u in [umin,0.5*umin,0.,0.5*umax,umax]{
                        let up=b.apply_action_to_soc(u,stock);let x=((up-lo)/delta).clamp(0.,(ROLL_N-1)as f64);let idx=(x as usize).min(ROLL_N-2);let weight=x-idx as f64;let cash=immediate_profit(b,u,0.);
                        for (arm, quotes) in prices.iter().enumerate() {
                            let f = future[arm][idx] * (1.0 - weight) + future[arm][idx + 1] * weight;
                            for (value, &price) in best[arm].iter_mut().zip(&quotes[usize::from(u < 0.0)]) {
                                *value = value.max(cash + f + u * price * DELTA_T);
                            }
                        }
                    }
                    for arm in 0..2{next[arm][k]=law.iter().zip(best[arm]).map(|((_,p),v)|p*v).sum();}
                    curves[j][k]=next[0][k]-next[1][k];
                }
                future=next;
            }
            adjust.push((i,curves));
        }
        Some(Self{start:step,len,live:stride,adjust})
    }
    fn discount(&self,c:&Challenge,s:&State,mode:usize,variant:usize,out:&mut[f64;100]){let j=s.time_step-self.start;if j>=self.len||j>=self.live{return;}
        let weight=match variant {4|5=>0.48,6=>0.24,_ if mode%2==1=>0.32,_=>0.72};
        for (i,values)in &self.adjust{let b=&c.batteries[*i];let dx=(b.soc_max_mwh-b.soc_min_mwh)/(ROLL_N-1)as f64;
            let x=((s.socs[*i]-b.soc_min_mwh)/dx).clamp(0.,(ROLL_N-1)as f64);let at=(x as usize).min(ROLL_N-2);
            let raw=(values[j][at+1]-values[j][at])/dx;let cap=0.2*c.market.day_ahead_prices[s.time_step][b.node].clamp(12.,150.);
            out[*i]+=(raw*weight).clamp(-cap,cap);
        }
    }
}



// Marginal stored-energy value uses known day-ahead prices, current state and the causal value table.
fn inventory_features(c:&Challenge,dps:&[BatteryDP],premium:&[Vec<[f64;3]>],i:usize,t:usize,soc:f64,fleet:f64)->[f64;16]{
    let b=&c.batteries[i];let day=&c.market.day_ahead_prices;let n=c.num_steps;let da=day[t][b.node];
    let x=(soc-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh)-0.5;
    let dp=&dps[i];let slope=|s:f64|{let lo=(s-0.025*b.capacity_mwh).max(b.soc_min_mwh);let hi=(s+0.025*b.capacity_mwh).min(b.soc_max_mwh);(dp_eval_future(dp,t,hi)-dp_eval_future(dp,t,lo))/(hi-lo).max(1e-8)};
    let mark=slope(soc);let span=0.14*b.capacity_mwh;let curv=slope((soc-span).max(b.soc_min_mwh))-slope((soc+span).min(b.soc_max_mwh));
    let dif=|k:usize|(day[(t+k).min(n-1)][b.node]-da)/25.;
    let near=(dif(2)+dif(5)+dif(9))/3.;let far=(dif(14)+dif(22)+dif(34))/3.;
    let sh=premium.get(t).and_then(|r|r.get(i)).copied().unwrap_or([0.;3]);let tail=(1.-(n-t)as f64/36.).max(0.);
    [1.,x,x*x*x*4.,(da-50.)/35.,(mark-da-sh[0])/30.,curv/30.,near,far,fleet,x*fleet,(sh[1]-sh[2])/12.,tail,tail*x,near*x,far*x,sh[0]/20.]
}
fn fleet_stock(c:&Challenge,s:&State)->f64 {
    let (mut e,mut cap)=(0.,0.);for (b,x) in c.batteries.iter().zip(&s.socs){e+=x-b.soc_min_mwh;cap+=b.soc_max_mwh-b.soc_min_mwh;} e/cap.max(1e-8)-0.5
}
