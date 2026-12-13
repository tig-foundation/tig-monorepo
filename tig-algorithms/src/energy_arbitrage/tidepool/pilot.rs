// Synthetic markets. These draws depend only on our own deterministic stream.
use super::{Fit, Grid, PILOT_CELLS};
use tig_challenges::energy_arbitrage::constants::*;

struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 12) as f64 + 0.5) / 4503599627370496.0
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

fn advance(e: &mut f64, span: f64, u: f64) {
    let ratio = if u > 0.0 { 1.0 / ETA_DISCHARGE } else { ETA_CHARGE };
    *e = (*e - u * DELTA_T * ratio).clamp(0.0, span);
}

impl Grid<'_> {
    fn sample(&self, t: usize, z: f64, r: &mut Stream, flags: &mut [bool], prices: &mut [f64]) {
        let m = &self.ch.market;
        flags.fill(false);
        for (&p, &(a, b)) in self.line_p[t].iter().zip(&self.ch.network.lines) {
            if p > r.uniform() {
                flags[a] = true;
                flags[b] = true;
            }
        }
        let premium = GAMMA_PRICE * r.normal().max(0.0);
        for (i, &da) in m.day_ahead_prices[t].iter().enumerate() {
            // Consume the identical stream at empty buses, omitting only
            // transcendental evaluations whose results are never observed.
            if !self.occupied[i] {
                r.uniform();
                r.uniform();
                if r.uniform() < m.params.jump_probability { r.uniform(); }
                continue;
            }
            let shock = RHO_SPATIAL.sqrt() * z + (1.0 - RHO_SPATIAL).sqrt() * r.normal();
            let mut p = da * (1.0 + MU_BIAS + m.params.volatility * shock);
            if flags[i] { p += premium; }
            if r.uniform() < m.params.jump_probability {
                let u = r.uniform().max(1e-10);
                p += da * (1.0 - u).powf(-1.0 / m.params.tail_index);
            }
            prices[i] = p.clamp(LAMBDA_MIN, LAMBDA_MAX);
        }
    }

    fn clip_radius(&self, t: usize, node: usize) -> f64 {
        let da = self.ch.market.day_ahead_prices[t][node];
        2.0 * (5.0 + self.ch.market.params.volatility * da)
    }

    // Estimate the mean and common-factor exposure of the signed grid rent.
    // Opposite common shocks in a pair center the factor at every time.
    pub(super) fn estimate(&self) -> (Vec<Vec<Fit>>, Vec<f64>) {
        let n = self.sites.len();
        let h = self.ch.num_steps;
        let cfg = &self.cfg;
        let mut fit = vec![vec![Fit::default(); n]; h];
        let mut loss = vec![0.0; h];
        if cfg.lean { return (fit, loss); }
        let mut flags = vec![false; self.ch.network.num_nodes];
        let mut prices = vec![0.0; self.ch.network.num_nodes];
        let mut r = Stream(0x4d32_ab58_73ec_ff15);
        for pass in 0..cfg.rounds {
            let tables = self.compile(&fit, PILOT_CELLS);
            let mut obs = vec![vec![Fit::default(); n]; h];
            let mut scale = vec![0.0; h];
            let mut requests = vec![[0.0; 2]; n];
            let mut fulfilled = vec![[0.0; 2]; n];
            let mut factors = vec![0.0; h];
            for path in 0..cfg.paths {
                if path % 2 == 0 {
                    for z in &mut factors { *z = r.normal(); }
                }
                let mut energy: Vec<_> = self.sites.iter().map(|s| 0.5 * s.span).collect();
                for t in 0..h {
                    let z = if path % 2 == 0 { factors[t] } else { -factors[t] };
                    self.sample(t, z, &mut r, &mut flags, &mut prices);
                    let result = self.clear(t, &energy, &prices, &tables[t + 1], true);
                    let (mut pos, mut neg) = (0.0_f64, 0.0_f64);
                    for (i, s) in self.sites.iter().enumerate() {
                        let x = result.action[i];
                        if s.node != self.ch.network.slack_bus {
                            pos += x.max(0.0);
                            neg += (-x).max(0.0);
                        }
                        if cfg.adapt {
                            let want = result.request[i];
                            let k = usize::from(want > 0.0);
                            requests[i][k] += want.abs();
                            fulfilled[i][k] += (x * want.signum()).clamp(0.0, want.abs());
                        }
                        advance(&mut energy[i], s.span, x);
                        let width = self.clip_radius(t, s.node);
                        let old = fit[t][i].toll;
                        let toll = old + (result.toll[i] - old).clamp(-width, width);
                        obs[t][i].toll += toll;
                        obs[t][i].beta += toll * z;
                    }
                    loss[t] += pos.min(neg) * (1.0 / ETA_DISCHARGE - ETA_CHARGE)
                        / (cfg.rounds * cfg.paths) as f64;
                    scale[t] += z * z;
                }
            }

            // Estimate relative charge and discharge availability separately.
            let mut avg = [0.0; 2];
            let mut factor = vec![[0.0; 2]; n];
            if cfg.adapt {
                for i in 0..n {
                    for k in 0..2 {
                        factor[i][k] = fulfilled[i][k] / requests[i][k].max(1.0);
                        avg[k] += factor[i][k] / n as f64;
                    }
                }
            }
            let weight = if pass == 0 { 1.0 } else { 0.55 };
            for t in 0..h {
                let lo = t.saturating_sub(3);
                let hi = h.min(t + 4);
                let size = ((hi - lo) * cfg.paths) as f64;
                let zz = scale[lo..hi].iter().sum::<f64>().max(size * 0.4);
                for (i, s) in self.sites.iter().enumerate() {
                    let mut rent = 0.0;
                    let mut sensitivity = 0.0;
                    for row in &obs[lo..hi] {
                        rent += row[i].toll;
                        sensitivity += row[i].beta;
                    }
                    let common = self.ch.market.day_ahead_prices[t][s.node]
                        * self.ch.market.params.volatility * RHO_SPATIAL.sqrt();
                    let old = &mut fit[t][i];
                    let slot = obs[t][i].toll / cfg.paths as f64;
                    let predicted = cfg.level * (rent / size * 0.65 + 0.35 * slot);
                    old.toll += weight * (predicted - old.toll);
                    if cfg.adapt && s.node != self.ch.network.slack_bus {
                        for k in 0..2 {
                            let rel = (factor[i][k] / avg[k].max(0.01)).clamp(0.25, 2.0);
                            old.capacity[k] += weight * (rel.sqrt() - 1.0 - old.capacity[k]);
                        }
                    }
                    let beta = cfg.beta * (sensitivity / zz).clamp(0.0, common);
                    old.beta += weight * (beta - old.beta);
                }
            }
        }
        (fit, loss)
    }

    // Reprice a short window from actual SOC. The initial action is only a
    // predictor. The callback clears again after the backward update.
    pub(super) fn refresh(&self, start: usize, e: &[f64], current: &[f64],
                          active: &mut [Vec<f64>], fixed: &[Vec<f64>], prior: &[Vec<Fit>]) {
        let cfg = &self.cfg;
        let end = self.ch.num_steps.min(start + cfg.reach);
        let n = e.len();
        let mut flags = vec![false; self.ch.network.num_nodes];
        let mut prices = vec![0.0; self.ch.network.num_nodes];
        let mut r = Stream(0xb34e_68b9_d201_c27b ^ (start as u64).wrapping_mul(0x759b1237));
        let mut factors = vec![0.0; end - start];
        let mut rent = vec![vec![0.0; n]; end - start];
        let first = self.clear(start, e, current, &active[start + 1], false);
        let mut after = e.to_vec();
        for (i, s) in self.sites.iter().enumerate() {
            advance(&mut after[i], s.span, first.action[i]);
        }
        drop(first);
        for k in 0..cfg.draws {
            let mut energy = after.clone();
            if k % 2 == 0 {
                for z in &mut factors { *z = r.normal(); }
            }
            for t in start + 1..end {
                let z = factors[t - start] * if k % 2 == 0 { 1.0 } else { -1.0 };
                self.sample(t, z, &mut r, &mut flags, &mut prices);
                let result = self.clear(t, &energy, &prices, &fixed[t + 1], true);
                for (i, s) in self.sites.iter().enumerate() {
                    let width = self.clip_radius(t, s.node);
                    let diff = cfg.level * result.toll[i] - prior[t][i].toll;
                    rent[t - start][i] += diff.clamp(-width, width) / cfg.draws as f64;
                    advance(&mut energy[i], s.span, result.action[i]);
                }
            }
        }
        let mut fresh = prior[start + 1..end].to_vec();
        for t in start + 1..end {
            let lo = (start + 1).max(t.saturating_sub(2));
            let hi = end.min(t + 3);
            for i in 0..n {
                let d = (lo..hi).map(|k| rent[k - start][i]).sum::<f64>() / (hi - lo) as f64;
                fresh[t - start - 1][i].toll += 0.85 * d;
            }
        }
        active[end].copy_from_slice(&fixed[end]);
        self.block(active, &fresh, cfg.cells, start + 1, end);
    }
}
