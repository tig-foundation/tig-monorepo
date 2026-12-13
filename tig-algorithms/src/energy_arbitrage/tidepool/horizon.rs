// Re-solve the entire remaining time window at each of the last decisions.
// The LP uses separate signed charge and discharge variables in MW. Their
// sum enters line constraints, their efficiency-weighted sum changes SOC.
use super::{clearing, Bid, Grid};
use tig_challenges::energy_arbitrage::{constants::*, State};

impl Grid<'_> {
    pub(super) fn endgame(&self, st: &State, e: &[f64], len: usize) -> Option<Vec<f64>> {
        let n = e.len();
        let t = st.time_step;
        let cols = 2 * n * len;
        let mut bids = Vec::with_capacity(cols);
        let mut rows = Vec::new();
        let mut limits = Vec::new();
        let mut offset = Vec::new();
        let params = &self.ch.market.params;
        let jump = params.jump_probability * params.tail_index / (params.tail_index - 1.0);
        for d in 0..len {
            for (i, s) in self.sites.iter().enumerate() {
                let price = if d == 0 {
                    st.rt_prices[s.node]
                } else {
                    let da = self.ch.market.day_ahead_prices[t + d][s.node];
                    let premium = self.prob[t + d][s.node] * GAMMA_PRICE * 0.39894228;
                    da * (1.0 + MU_BIAS + jump) + premium
                };
                let (lo, hi) = if d == 0 { s.bounds(e[i]) } else { (-s.mw, s.mw) };
                for (a, b, p) in [(lo, 0.0, price + KAPPA_TX), (0.0, hi, price - KAPPA_TX)] {
                    let mut bid = Bid::default();
                    bid.start(a);
                    for j in 1..=3 {
                        let y = a + (b - a) * (j as f64 / 3.0);
                        let cost = s.deg * DELTA_T * (y + bid.knot[bid.slope.len()]);
                        bid.push(y, p - cost);
                    }
                    bids.push(bid);
                }
            }
            for (l, r) in self.rows.iter().enumerate() {
                let mut row = vec![0.0; cols];
                for (i, &x) in r.iter().enumerate() {
                    let j = 2 * (d * n + i);
                    row[j] = x;
                    row[j + 1] = x;
                }
                rows.push(row);
                limits.push(self.limits[l]);
                offset.push(self.base[t + d][l]);
            }
        }
        for (i, s) in self.sites.iter().enumerate() {
            let mut row = vec![0.0; cols];
            for d in 0..len {
                let j = 2 * (d * n + i);
                row[j] = ETA_CHARGE;
                row[j + 1] = 1.0 / ETA_DISCHARGE;
                if d > 0 {
                    // Center 0 <= e - dt * row.u <= span between two bounds.
                    rows.push(row.clone());
                    limits.push(0.5 * s.span / DELTA_T);
                    offset.push((0.5 * s.span - e[i]) / DELTA_T);
                }
            }
        }
        let result = clearing::solve(bids, &rows, &offset, &limits)?;
        Some((0..n).map(|i| result.action[2*i] + result.action[2*i + 1]).collect())
    }
}
