use super::*;

pub(super) fn destinations(
    low: f64,
    current: f64,
    high: f64,
    grid: impl Iterator<Item = f64>,
) -> impl Iterator<Item = f64> {
    [low, current, high]
        .into_iter()
        .chain(grid.filter(move |&x| low < x && x < high && x != current))
}

pub(super) fn power(current: f64, next: f64, charge: f64, discharge: f64) -> f64 {
    if next > current {
        (current - next) / (DT * charge)
    } else {
        (current - next) * discharge / DT
    }
}

pub(super) fn refresh_step(rents: &[f64], fee: f64) -> Option<usize> {
    const DAY: usize = 96;
    const LEAD: usize = 16;
    const ENDGAME: usize = 6;
    let mut peak = fee;
    let mut step = None;
    for row in rents.chunks_exact(DAY) {
        for (offset, rent) in row[DAY / 2..DAY - ENDGAME].iter().enumerate() {
            if rent.abs() > peak {
                peak = rent.abs();
                step = Some((DAY / 2 + offset - LEAD).min(2 * DAY / 3));
            }
        }
    }
    step
}

pub(super) fn revise_rent(old: f64, plus: f64, minus: f64, fee: f64) -> f64 {
    let shift = 0.5 * (plus + minus) - old;
    if shift == 0.0 {
        return old;
    }
    let uncertainty = 0.5 * (plus - minus);
    let signal = shift * shift;
    let gain = 0.5 * signal / (signal + uncertainty * uncertainty + fee * fee);
    old + gain * shift
}

pub(super) struct Forecast {
    rents: Vec<f64>,
    active: Vec<bool>,
}

impl Forecast {
    pub(super) fn new(ch: &Challenge, rents: Vec<f64>) -> Self {
        let mut activity = vec![0.0_f64; ch.num_steps];
        for row in rents.chunks_exact(ch.num_steps) {
            for (peak, rent) in activity.iter_mut().zip(row) {
                *peak = peak.max(rent.abs());
            }
        }
        let mut steps: Vec<_> = (1..ch.num_steps.saturating_sub(ENDGAME_STEPS)).collect();
        steps.sort_unstable_by(|&a, &b| activity[b].total_cmp(&activity[a]).then(a.cmp(&b)));
        let mut active = vec![false; ch.num_steps];
        for &t in steps.iter().take(ch.num_steps / 4) {
            active[t] = activity[t] > TX * DT;
        }
        Self { rents, active }
    }

    pub(super) fn update(
        &self,
        ch: &Challenge,
        state: &State,
        values: &[f64],
        net: &Net,
        proposal: &[f64],
    ) -> Option<Vec<f64>> {
        let step = state.time_step + 1;
        if !self.active.get(step).copied().unwrap_or(false) {
            return None;
        }
        let mut next = ch
            .take_step(
                state,
                proposal,
                NextRTPrices::Override(ch.market.day_ahead_prices[step].clone()),
            )
            .ok()?;
        let mut adjustment = vec![0.0; ch.batteries.len()];
        let hint = DECISION_HINTS.with(|d| d.borrow().get(step).cloned().unwrap_or_default());
        for sign in [-1.0, 1.0] {
            let shock = sign * constants::RHO_SPATIAL.sqrt() * ch.market.params.volatility;
            for (node, price) in next.rt_prices.iter_mut().enumerate() {
                let mean = ch.market.day_ahead_prices[step][node];
                *price = (mean * (1.0 + shock) + PREMIUM_MEAN * premium_prob(step, node))
                    .clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX);
            }
            let (_, fresh, _) = lp_step_duals(ch, &next, values, net, 1, &hint, true, &[])?;
            for (i, b) in ch.batteries.iter().enumerate() {
                let trial = Probe {
                    battery: b,
                    grid: &net.bid_grid[i],
                    values,
                    index: i,
                    horizon: ch.num_steps,
                    price: next.rt_prices[b.node],
                    old: self.rents[i * ch.num_steps + step],
                    new: fresh[i],
                    step,
                };
                adjustment[i] += 0.25 * trial.slope(next.socs[i]);
            }
        }
        if adjustment.iter().any(|x| !x.is_finite()) {
            return None;
        }
        adjustment
            .iter()
            .any(|x| x.abs() > TX)
            .then_some(adjustment)
    }
}

struct Probe<'a> {
    battery: &'a Battery,
    grid: &'a [f64; S],
    values: &'a [f64],
    index: usize,
    horizon: usize,
    price: f64,
    old: f64,
    new: f64,
    step: usize,
}

impl Probe<'_> {
    fn slope(&self, soc: f64) -> f64 {
        if self.old == self.new {
            return 0.0;
        }
        let b = self.battery;
        let span = (b.soc_max_mwh - b.soc_min_mwh) / (S - 1) as f64;
        let left = (soc - span).max(b.soc_min_mwh);
        let right = (soc + span).min(b.soc_max_mwh);
        let limit = self.price.abs().max(1.0) * 0.25;
        ((self.change(right) - self.change(left)) / (right - left)).clamp(-limit, limit)
    }

    fn change(&self, soc: f64) -> f64 {
        let b = self.battery;
        let low = (soc - b.power_discharge_mw * DT / b.efficiency_discharge).max(b.soc_min_mwh);
        let high = (soc + b.power_charge_mw * DT * b.efficiency_charge).min(b.soc_max_mwh);
        let (mut before, mut after) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for target in destinations(low, soc, high, self.grid.iter().copied()) {
            let action = power(soc, target, b.efficiency_charge, b.efficiency_discharge);
            let future = interpolate(
                self.values,
                self.index,
                self.step + 1,
                target,
                b.capacity_mwh,
                self.horizon,
            );
            let value = pnl(action, self.price, b.capacity_mwh) + future;
            before = before.max(value - self.old * action);
            after = after.max(value - self.new * action);
        }
        after - before
    }
}
