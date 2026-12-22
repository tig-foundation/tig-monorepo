use super::*;

thread_local! {
    pub(super) static VARIANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    pub(super) static REUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) struct Plan {
    pub level: u8,
    pub hints: Vec<Vec<(usize, usize)>>,
}

struct Offer {
    action: Vec<f64>,
    surplus: f64,
    lost: f64,
    recovered: f64,
    binding: Option<(usize, usize)>,
}

fn fraction(base: f64, delta: f64, limit: f64) -> f64 {
    if base + delta > limit && delta > 0.0 {
        ((limit - base) / delta).max(0.0)
    } else if base + delta < -limit && delta < 0.0 {
        ((-limit - base) / delta).max(0.0)
    } else {
        1.0
    }
}

fn project(ch: &Challenge, t: usize, prices: &[f64], bounds: &[(f64, f64)], repair: bool) -> Offer {
    let net = &ch.network;
    let mut base = ch.exogenous_injections[t].clone();
    base[net.slack_bus] = 0.0;
    base[net.slack_bus] = -base.iter().sum::<f64>();
    let mut flows = net.compute_flows(&base);
    let mut move_mw = vec![0.0; net.num_nodes];
    let horizon = (ch.num_steps - t - 1).min(16);
    let future = &ch.market.day_ahead_prices[t + 1..t + 1 + horizon];
    let mut proposals = Vec::with_capacity(ch.num_batteries);
    let mut surplus = 0.0;
    for (i, b) in ch.batteries.iter().enumerate() {
        let reserve = future.iter().map(|p| p[b.node]).sum::<f64>() / horizon.max(1) as f64;
        let sell = prices[b.node] - reserve / b.efficiency_discharge - constants::KAPPA_TX;
        let buy = reserve * b.efficiency_charge - prices[b.node] - constants::KAPPA_TX;
        let (amount, margin) = if sell > 0.0 {
            (bounds[i].1, sell)
        } else if buy > 0.0 {
            (bounds[i].0, buy)
        } else {
            (0.0, 0.0)
        };
        move_mw[b.node] += amount;
        move_mw[net.slack_bus] -= amount;
        surplus += amount.abs() * margin;
        proposals.push((i, amount, margin));
    }
    let delta = net.compute_flows(&move_mw);
    let mut scale = 1.0;
    let mut binding = None;
    for (l, (&f, &d)) in flows.iter().zip(&delta).enumerate() {
        let allowed = fraction(f, d, net.flow_limits[l]);
        if allowed < scale {
            scale = allowed;
            binding = Some((l, usize::from(d < 0.0)));
        }
    }
    let mut action: Vec<_> = proposals.iter().map(|&(_, a, _)| scale * a).collect();
    let mut recovered = 0.0;
    if repair && scale < 1.0 {
        for (f, &d) in flows.iter_mut().zip(&delta) {
            *f += scale * d;
        }
        proposals.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        for (i, target, margin) in proposals {
            let residual = target - action[i];
            if residual == 0.0 {
                continue;
            }
            let node = ch.batteries[i].node;
            let effect = |row: &[f64]| residual * (row[node] - row[net.slack_bus]);
            let mut share = 1.0_f64;
            for (l, row) in net.ptdf.iter().enumerate() {
                share = share.min(fraction(flows[l], effect(row), net.flow_limits[l]));
                if share == 0.0 {
                    break;
                }
            }
            if share > 0.0 {
                for (f, row) in flows.iter_mut().zip(&net.ptdf) {
                    *f += share * effect(row);
                }
                action[i] = (action[i] + share * residual).clamp(bounds[i].0, bounds[i].1);
                recovered += share * residual.abs() * margin;
            }
        }
    }
    Offer {
        action,
        surplus,
        lost: (1.0 - scale) * surplus,
        recovered,
        binding,
    }
}

#[inline(never)]
fn survey(ch: &Challenge) -> (Vec<Vec<(usize, usize)>>, i64, i64) {
    let mut hints = vec![Vec::new(); ch.num_steps];
    let bounds: Vec<_> = ch
        .batteries
        .iter()
        .map(|b| (-b.power_charge_mw, b.power_discharge_mw))
        .collect();
    let mut surplus = 0.0;
    let mut lost = 0.0;
    let mut recovered = 0.0;
    for t in (0..ch.num_steps).step_by(ch.num_steps / 12) {
        let offer = project(ch, t, &ch.market.day_ahead_prices[t], &bounds, true);
        surplus += offer.surplus;
        lost += offer.lost;
        recovered += offer.recovered;
        if let Some(side) = offer.binding {
            hints[t].push(side);
        }
    }
    let ppm = |v: f64| (v * 1e6 / surplus.max(1e-9)).round() as i64;
    (hints, ppm(lost), ppm(recovered))
}

pub fn solve(
    ch: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    hp: &Option<Map<String, Value>>,
) -> Result<()> {
    if !matches!(
        (ch.num_batteries, ch.num_steps),
        (10 | 20, 96) | (40 | 60 | 100, 192)
    ) {
        return Err(anyhow!("unsupported dispatch dimensions"));
    }
    let mut settings = hp.clone().unwrap_or_default();
    let request = settings.remove("effort").unwrap_or(Value::Null);
    let quality_default = settings.is_empty() && request.is_null();
    let mode = request
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or(if quality_default {
            "quality"
        } else {
            "adaptive"
        });
    let variant = match request.get("variant") {
        Some(number) => number
            .as_u64()
            .filter(|&v| v <= 12)
            .ok_or_else(|| anyhow!("invalid dispatch variant"))? as u8,
        None if mode == "quality" => 9,
        None => 0,
    };
    if variant >= 3 && (mode != "quality" || !settings.is_empty()) {
        return Err(anyhow!("quality variants require the built-in track settings"));
    }
    let variant = match (ch.num_batteries, variant) {
        (20 | 100, 3..=12) => 1,
        (10 | 40, 5..=12) => 3,
        _ => variant,
    };
    VARIANT.with(|v| v.set(variant));
    if matches!(mode, "project" | "recover") {
        let result = ch.grid_optimize(&|c, s| {
            Ok(project(
                c,
                s.time_step,
                &s.rt_prices,
                &s.action_bounds,
                mode == "recover",
            )
            .action)
        })?;
        return save(&result);
    }
    let manual = !settings.is_empty() && request.is_null();
    let skip = manual || mode == "original";
    let reuse = request
        .get("reuse")
        .and_then(Value::as_bool)
        .unwrap_or(!skip && mode != "screen");
    REUSE.with(|v| v.set(reuse));
    let (mut hints, lost, gain) = if skip || (mode == "quality" && ch.num_batteries > 20) {
        (vec![vec![]; ch.num_steps], 0, 0)
    } else {
        survey(ch)
    };
    let cut = |key: &str, default: i64| request.get(key).and_then(Value::as_i64).unwrap_or(default);
    let signal = if request.get("feature").and_then(Value::as_str) == Some("lost") {
        lost
    } else {
        gain
    };
    let level = if manual {
        2
    } else {
        match mode {
            "quality" => match (ch.num_batteries, variant) {
                (60, 3..=12) => 0,
                (10, _) | (40, 4) => 1,
                _ => 2,
            },
            "original" | "screen" | "deep" => 2,
            "cheap" => 0,
            "repair" => 1,
            "adaptive" => {
                let low = cut("low", 80000);
                let high = cut("high", 260000);
                let stages = [cut("left", 0), cut("middle", 1), cut("right", 2)];
                if low > high || stages.iter().any(|&s| !(0..=2).contains(&s)) {
                    return Err(anyhow!("invalid effort policy"));
                }
                stages[usize::from(signal >= low) + usize::from(signal >= high)] as u8
            }
            _ => return Err(anyhow!("unknown effort mode")),
        }
    };
    if skip || mode == "screen" || request.get("cold") == Some(&Value::Bool(true)) {
        for row in &mut hints {
            row.clear();
        }
    }
    if request.get("trace") == Some(&Value::Bool(true)) {
        eprintln!("dispatch lost={} gain={} level={}", lost, gain, level);
    }
    let plan = Plan { level, hints };
    let options = (!settings.is_empty()).then_some(settings);
    if ch.num_batteries <= 30 {
        return value_tables::solve_challenge(ch, save, plan);
    }
    solve_fleet(ch, save, &options, level)
}
