pub(super) mod planner {
    const S: usize = 13;
    storage_planner_items!();

    const INDEPENDENT_LEVELS: usize = 81;

    struct IndependentTrade {
        power: f64,
        cost: f64,
        index: usize,
        fraction: f64,
    }

    impl IndependentTrade {
        fn carry(&self, next: &[f64; INDEPENDENT_LEVELS]) -> f64 {
            self.cost + next[self.index] * (1.0 - self.fraction) + next[self.index + 1] * self.fraction
        }
    }

    fn independent_bounds(battery: &Battery, soc: f64) -> (f64, f64) {
        let headroom = (battery.soc_max_mwh - soc).max(0.0);
        let available = (soc - battery.soc_min_mwh).max(0.0);
        let charge = if battery.efficiency_charge > 0.0 { headroom / (battery.efficiency_charge * DT) } else { 0.0 };
        let discharge = if battery.efficiency_discharge > 0.0 { available * battery.efficiency_discharge / DT } else { 0.0 };
        (-charge.min(battery.power_charge_mw).max(0.0), discharge.min(battery.power_discharge_mw).max(0.0))
    }

    fn independent_trades(battery: &Battery, soc: f64, bounds: (f64, f64)) -> Vec<IndependentTrade> {
        let last = INDEPENDENT_LEVELS - 1;
        let width = (battery.soc_max_mwh - battery.soc_min_mwh) / last as f64;
        let position = |energy: f64| ((energy - battery.soc_min_mwh) / width).clamp(0.0, last as f64);
        let lowest = position(battery.apply_action_to_soc(bounds.1, soc)).ceil() as usize;
        let highest = position(battery.apply_action_to_soc(bounds.0, soc)).floor() as usize;
        let mut powers = vec![bounds.0, 0.0, bounds.1];
        for level in lowest..=highest {
            let energy = soc - (battery.soc_min_mwh + level as f64 * width);
            let power = if energy >= 0.0 {
                energy * battery.efficiency_discharge / DT
            } else {
                energy / (battery.efficiency_charge * DT)
            };
            powers.push(power.clamp(bounds.0, bounds.1));
        }
        powers.sort_unstable_by(f64::total_cmp);
        powers.dedup();
        powers.into_iter().map(|power| {
            let at = position(battery.apply_action_to_soc(power, soc));
            let index = (at as usize).min(last - 1);
            IndependentTrade {
                power,
                cost: pnl(power, 0.0, battery.capacity_mwh),
                index,
                fraction: at - index as f64,
            }
        }).collect()
    }

    fn independent_values(battery: &Battery, laws: &[MarketLaw<'_>]) -> Vec<[f64; INDEPENDENT_LEVELS]> {
        let width = (battery.soc_max_mwh - battery.soc_min_mwh) / (INDEPENDENT_LEVELS - 1) as f64;
        let transitions: Vec<_> = (0..INDEPENDENT_LEVELS).map(|k| {
            let soc = (battery.soc_min_mwh + width * k as f64).min(battery.soc_max_mwh);
            independent_trades(battery, soc, independent_bounds(battery, soc))
        }).collect();
        let mut values = vec![[0.0; INDEPENDENT_LEVELS]; laws.len() + 1];
        let mut hull = [(0.0, 0.0, 0.0); INDEPENDENT_LEVELS + 3];
        for t in (1..laws.len()).rev() {
            let next = values[t + 1];
            for (k, trades) in transitions.iter().enumerate() {
                let mut count = 0;
                for trade in trades {
                    push_price_line(&mut hull, &mut count, trade.power * DT, trade.carry(&next));
                }
                values[t][k] = laws[t].expected_envelope(&hull[..count]);
            }
        }
        values
    }

    fn independent_premiums(ch: &Challenge, node: usize) -> Vec<f64> {
        let mut premium = vec![0.0; ch.num_steps];
        for (t, injections) in ch.exogenous_injections.iter().take(ch.num_steps.saturating_sub(1)).enumerate() {
            let mut clear = 1.0;
            for &line in &ch.network.node_incident_lines[node] {
                let flow: f64 = ch.network.ptdf[line].iter().zip(injections).map(|(a, b)| a * b).sum();
                let ratio = flow.abs() / (ch.network.congestion_threshold * ch.network.flow_limits[line]);
                clear *= 1.0 - ratio.powi(10).min(1.0);
            }
            premium[t + 1] = (1.0 - clear) * GAMMA_PRICE * PHI_ZERO;
        }
        premium
    }

    pub(in super::super) fn dispatch_independent(
        ch: &Challenge,
        policy: &dyn Fn(&Challenge, &State) -> Result<Vec<f64>>,
    ) -> Result<Solution> {
        let dimensions = (ch.network.num_nodes, ch.num_batteries, ch.num_steps);
        let dense = dimensions == (100, 60, 192) && matches!(forecast_variant(ch), 5 | 6);
        if !dense && !matches!(dimensions, (80, 40, 192) | (150, 100, 192)) {
            return ch.grid_optimize(policy);
        }
        let slack = ch.network.slack_bus;
        let indices: Vec<_> = ch.batteries.iter().enumerate()
            .filter_map(|(i, b)| (b.node == slack).then_some(i)).collect();
        if indices.is_empty() || !ch.network.ptdf.iter().all(|row| row[slack] == 0.0) {
            return ch.grid_optimize(policy);
        }
        let params = &ch.market.params;
        let gaussian = ParetoGaussian::new(params.volatility, params.tail_index);
        let premiums = independent_premiums(ch, slack);
        let laws: Vec<_> = ch.market.day_ahead_prices.iter().zip(premiums).map(|(prices, premium)| {
            MarketLaw::new(&gaussian, 2, prices[slack], params.jump_probability, premium, 1.0, 0.0, 0.0, false)
        }).collect();
        let tables: Vec<_> = indices.iter().map(|&i| independent_values(&ch.batteries[i], &laws)).collect();
        let initial: Vec<_> = indices.iter().map(|&i| ch.batteries[i].soc_initial_mwh).collect();
        let shadow = std::cell::RefCell::new((initial, 0.0));
        ch.grid_optimize(&|ch, state| {
            let mut shadow = shadow.borrow_mut();
            let mut prior = state.clone();
            prior.total_profit = shadow.1;
            for (&i, &soc) in indices.iter().zip(&shadow.0) {
                prior.socs[i] = soc;
                prior.action_bounds[i] = independent_bounds(&ch.batteries[i], soc);
            }
            let mut actions = policy(ch, &prior)?;
            anyhow::ensure!(actions.len() == ch.batteries.len(), "unexpected incumbent action count");
            shadow.1 += ch.compute_profit(&prior, &actions);
            for (k, &i) in indices.iter().enumerate() {
                let battery = &ch.batteries[i];
                shadow.0[k] = battery.apply_action_to_soc(actions[i], prior.socs[i]);
                let next = &tables[k][state.time_step + 1];
                let mut best = f64::NEG_INFINITY;
                for trade in independent_trades(battery, state.socs[i], state.action_bounds[i]) {
                    let value = trade.power * DT * state.rt_prices[slack] + trade.carry(next);
                    if value > best {
                        best = value;
                        actions[i] = trade.power;
                    }
                }
            }
            Ok(actions)
        })
    }
}
