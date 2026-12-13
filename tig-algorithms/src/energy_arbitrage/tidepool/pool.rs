// Aggregate inventory excludes the slack location, whose column is zero.
use super::{value, Fit, Grid, Law, Site};
use tig_challenges::energy_arbitrage::{constants::*, MarketParams};

pub(super) struct Pool {
    span: f64,
    rows: Vec<Vec<f64>>,
}

fn marginal(row: &[f64], fraction: f64) -> f64 {
    let q = (fraction * row.len() as f64 - 0.5).clamp(0.0, (row.len() - 1) as f64);
    let j = q as usize;
    row[j] + (q - j as f64) * (row[(j + 1).min(row.len() - 1)] - row[j])
}

impl Pool {
    pub fn new(g: &Grid, loss: &[f64]) -> Self {
        let ch = g.ch;
        let slack = ch.network.slack_bus;
        let connected = || g.sites.iter().filter(|s| s.node != slack);
        let span = connected().map(|s| s.span).sum::<f64>().max(1.0);
        let unit = Site { span, ..Site::default() };
        // Aggregate transfer must traverse the cut around the slack bus.
        // Approximate losses as 15% of fleet MW trading at about 10% loss.
        let cut: f64 = ch.network.node_incident_lines[slack].iter().map(|&l| g.limits[l]).sum();
        let typical_loss = 0.015 * g.sites.iter().map(|s| s.mw).sum::<f64>();
        let bins = 192;
        let mut rows = vec![vec![0.0; bins]; ch.num_steps + 1];
        let mut scratch = vec![0.0; bins + 1];
        // Only the common price component is modeled in this correction.
        let mut law = Law::new(&MarketParams {
            volatility: ch.market.params.volatility * RHO_SPATIAL.sqrt(),
            jump_probability: 0.0,
            tail_index: ch.market.params.tail_index,
        });
        for t in (0..ch.num_steps).rev() {
            let max_transfer = |dir: f64| {
                if g.cfg.lean {
                    return cut + dir * ch.exogenous_injections[t][slack];
                }
                let mut m = g.market.borrow_mut();
                for (s, b) in g.sites.iter().zip(&mut m.bids) {
                    let end = if s.node == slack { 0.0 } else { s.mw };
                    b.start(if dir > 0.0 { 0.0 } else { -end });
                    b.push(if dir > 0.0 { end } else { 0.0 }, dir);
                }
                m.auction(&g.rows, &g.base[t], &g.limits, &g.candidates[t]);
                m.result.action.iter().sum::<f64>() * dir
            };
            let da = connected().map(|s| {
                let price = ch.market.day_ahead_prices[t][s.node];
                s.span * (price + g.prob[t][s.node] * GAMMA_PRICE * 0.39894228)
            }).sum::<f64>() / span;
            // Offset the two envelopes by estimated loss on simultaneous
            // imports and exports. These are forecasts, never dispatch limits.
            let lost = if g.cfg.lean { typical_loss } else { loss[t] };
            let sell = max_transfer(1.0) * g.cfg.room + lost * ETA_DISCHARGE;
            let buy = (max_transfer(-1.0) * g.cfg.room - lost / ETA_CHARGE).max(0.0);
            let prices = law.prices(da, 0.0, Fit::default(), f64::INFINITY);
            let (prev, next) = rows.split_at_mut(t + 1);
            value::backward(&unit, &next[0], &mut prev[t], prices, (buy, sell), &mut scratch);
        }
        Self { span, rows }
    }

    pub fn correction(&self, g: &Grid, t: usize, e: &[f64], v: &[f64]) -> f64 {
        let mut total = 0.0;
        let mut implied = 0.0;
        for (i, (s, row)) in g.sites.iter().zip(v.chunks_exact(v.len() / e.len())).enumerate() {
            if s.node == g.ch.network.slack_bus { continue; }
            total += e[i];
            implied += s.span * marginal(row, e[i] / s.span);
        }
        g.cfg.pool * (marginal(&self.rows[t], total / self.span) - implied / self.span)
    }
}
