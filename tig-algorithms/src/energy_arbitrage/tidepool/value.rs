// Work in $/MWh of stored energy. Backward induction needs slopes only.
use super::Site;
use tig_challenges::energy_arbitrage::{constants::*, MarketParams};

#[derive(Default, Clone, Copy)]
pub(super) struct Fit {
    pub toll: f64,
    pub beta: f64,
    pub capacity: [f64; 2],
}

type Atom = (f64, f64);

// Conditional means and probability masses of standard normal bins.
const FINE: &[Atom] = &[
    (-3.3808598376407, 0.0009513951229),
    (-2.9521902059112, 0.0013398891608),
    (-2.6837798056485, 0.0028675059671),
    (-2.4153777065542, 0.0057077718975),
    (-2.1469831376379, 0.0105671199658),
    (-1.8785953097053, 0.0181959717649),
    (-1.6102134171248, 0.0291422581743),
    (-1.3418366396816, 0.0434111336376),
    (-1.0734641445094, 0.0601463923219),
    (-0.8050950880919, 0.0775084444589),
    (-0.5367286183209, 0.0929008730009),
    (-0.2683638766028, 0.1035671816929),
    (0.0, 0.1073881256688),
    (0.2683638766028, 0.1035671816929),
    (0.5367286183209, 0.0929008730009),
    (0.8050950880919, 0.0775084444589),
    (1.0734641445094, 0.0601463923219),
    (1.3418366396816, 0.0434111336376),
    (1.6102134171248, 0.0291422581743),
    (1.8785953097053, 0.0181959717649),
    (2.1469831376379, 0.0105671199658),
    (2.4153777065542, 0.0057077718975),
    (2.6837798056485, 0.0028675059671),
    (2.9521902059112, 0.0013398891608),
    (3.3808598376407, 0.0009513951229),
];
const COARSE: &[Atom] = &[
    (-1.7869994987062, 0.0934175089935),
    (-0.8251827462697, 0.2365510446671),
    (0.0, 0.3400628926788),
    (0.8251827462697, 0.2365510446671),
    (1.7869994987062, 0.0934175089935),
];
const POSITIVE: &[Atom] = &[
    (0.1973478084875, 0.1554217416103),
    (0.5920501385860, 0.1327228598063),
    (0.9867725272611, 0.0967857283617),
    (1.4202978972374, 0.0705042074632),
    (1.9566028732622, 0.0351787572237),
    (2.6865890084223, 0.0093867055348),
];

pub(super) struct Law {
    jump: Vec<Atom>,
    sigma: f64,
    atoms: Vec<Atom>,
}

impl Law {
    pub fn new(params: &MarketParams) -> Self {
        // Integrate x^(-1/alpha) over bins of survival probability.
        let r = params.jump_probability;
        let mut jump = vec![(0.0, 1.0 - r)];
        let exponent = 1.0 - params.tail_index.recip();
        let bins = [0.0_f64, 1e-6, 1e-4, 0.003, 0.03, 0.14, 0.4, 0.7, 1.0];
        for p in bins.windows(2) {
            let mass = p[1] - p[0];
            let mean = (p[1].powf(exponent) - p[0].powf(exponent)) / (mass * exponent);
            jump.push((mean, r * mass));
        }
        Self { jump, sigma: params.volatility, atoms: Vec::with_capacity(360) }
    }

    // Capstone replaces the premium and conditional jump size by their
    // means. The jump lies above the largest Gaussian bin at sigma=0.30.
    pub fn compact(&mut self, da: f64, prob: f64) -> &[Atom] {
        self.atoms.clear();
        let premium = prob * GAMMA_PRICE * 0.39894228;
        let (mean, mass) = self.jump.iter().skip(1)
            .fold((0.,0.), |(x,y),&(v,w)| (x+v*w,y+w));
        for &(z,w) in FINE {
            let price = (da * (1.0 + self.sigma * z) + premium).clamp(LAMBDA_MIN, LAMBDA_MAX);
            self.atoms.push((price, w * (1.0 - mass)));
        }
        if mass > 0.0 {
            let price = (da * (1.0 + mean / mass) + premium).clamp(LAMBDA_MIN, LAMBDA_MAX);
            self.atoms.push((price, mass));
        }
        &self.atoms
    }

    pub fn prices(&mut self, da: f64, prob: f64, fit: Fit, ceiling: f64) -> &[Atom] {
        self.atoms.clear();
        let p = if prob < 1e-10 { 0.0 } else { prob };
        let sigma = self.sigma * da;
        let common = RHO_SPATIAL.sqrt() * sigma;
        // Affine projection of line rents on the common shock. The residual
        // normal has two independent sources. Node jumps stay unscaled.
        let adjusted = ((common - fit.beta).powi(2) + (1.0 - RHO_SPATIAL) * sigma * sigma).sqrt();
        // Beyond the highest possible marginal selling cost the optimized
        // payoff is affine in price. Its mass and first moment suffice.
        let (mut mass_high, mut sum_high) = (0.0, 0.0);
        let mut add = |price: f64, mass: f64| {
            let net = price - fit.toll;
            if net > ceiling {
                mass_high += mass;
                sum_high += mass * net;
            } else {
                self.atoms.push((net, mass));
            }
        };
        for &(jump, w) in &self.jump {
            if w == 0.0 { continue; }
            let offset = da * (1.0 + MU_BIAS + jump);
            let normal = if jump == 0.0 { FINE } else { COARSE };
            for &(z, mass) in normal {
                let price = (offset + adjusted * z).clamp(LAMBDA_MIN, LAMBDA_MAX);
                add(price, w * (1.0 - 0.5 * p) * mass);
            }
            if p < 1e-10 { continue; }
            for &(spike, u) in POSITIVE {
                for &(z, v) in COARSE {
                    let price = (offset + adjusted * z + GAMMA_PRICE * spike)
                        .clamp(LAMBDA_MIN, LAMBDA_MAX);
                    add(price, w * p * u * v);
                }
            }
        }
        self.atoms.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        if mass_high > 0.0 {
            self.atoms.push((sum_high / mass_high, mass_high));
        }
        &self.atoms
    }
}

// For each continuation cell, a discharge contributes
//   integral_0^width [p - TX - v / eta_d - wear * distance]_+
// in grid energy. Charge uses the mirror put payoff. Sweep prices once
// per direction as the strike moves monotonically. Only atoms crossing
// the tiny wear band require an explicit fractional integral.
fn options<const SELL: bool>(v: &[f64], prices: &[Atom], gain: &mut [f64],
                            width: f64, conversion: f64, wear: f64) {
    let n = v.len();
    let max_steps = width.ceil() as usize;
    let edge_width = wear * width;
    let mut active = 0;
    let mut mass = 0.0;
    let mut first = 0.0;
    let get = |i: usize| {
        if SELL { prices[prices.len() - 1 - i] } else { (-prices[i].0, prices[i].1) }
    };
    for j in 0..n {
        let cell = if SELL { j } else { n - 1 - j };
        let strike = KAPPA_TX + if SELL { v[cell] * conversion } else { -v[cell] * conversion };
        while active < prices.len() {
            let (x, p) = get(active);
            if x < strike + edge_width { break; }
            mass += p;
            first += x * p;
            active += 1;
        }
        let mut last = active;
        while last < prices.len() && get(last).0 > strike { last += 1; }
        if last == 0 { continue; }
        let a = ((first - mass * strike) / conversion).max(0.0);
        let b = mass * wear / conversion;
        let reach = if SELL { n - cell } else { cell + 1 };
        let steps = reach.min(max_steps);
        // Most 24-cell updates hit at most two intervals with no atom
        // inside the wear band. Keep the same floating point addition order.
        if last == active && steps <= 2 {
            if steps > 0 {
                let i = if SELL { cell + 1 } else { cell };
                let span = width.min(1.0);
                gain[i] += span * (a - b * (0.5 * span));
            }
            if steps == 2 {
                let i = if SELL { cell + 2 } else { cell - 1 };
                let span = (width - 1.0).min(1.0);
                gain[i] += span * (a - b * (1.0 + 0.5 * span));
            }
            continue;
        }
        for d in 0..steps {
            let i = if SELL { cell + 1 + d } else { cell - d };
            let l = d as f64;
            let span = (width - l).min(1.0);
            let mut payoff = span * (a - b * (l + 0.5 * span));
            for k in active..last {
                let (x, p) = get(k);
                let edge = (x - strike) - wear * l;
                if edge > 0.0 {
                    let length = (edge / wear).min(span);
                    payoff += (p / conversion) * length * (edge - 0.5 * wear * length);
                }
            }
            gain[i] += payoff;
        }
    }
}

pub(super) fn backward(site: &Site, v: &[f64], next: &mut [f64], prices: &[Atom],
                       power: (f64, f64), gain: &mut [f64]) {
    let step = site.span / v.len() as f64;
    let wear = 2.0 * site.deg * step;
    gain.fill(0.0);
    options::<true>(v, prices, gain, power.1 * DELTA_T / (ETA_DISCHARGE * step),
                    1.0 / ETA_DISCHARGE, wear * ETA_DISCHARGE);
    options::<false>(v, prices, gain, power.0 * DELTA_T * ETA_CHARGE / step,
                     ETA_CHARGE, wear / ETA_CHARGE);
    let mut ceiling = f64::INFINITY;
    for i in 0..v.len() {
        // Monotone, nonnegative marginal-value projection.
        ceiling = (v[i] + gain[i + 1] - gain[i]).clamp(0.0, ceiling);
        next[i] = ceiling;
    }
}
