use super::progress::{self, Progress};
use super::baseline::baseline_distance;
use serde_json::{Map, Value};
use tig_challenges::vehicle_routing::Challenge;

const SCALE: f64 = 1.0;
const BELOW: f64 = 0.004;
const BELOW_SENT: f64 = 0.003;
const BELOW_DEFAULT_TARGET_LATE: f64 = 0.003;
const LATE_TRACKS: [usize; 2] = [600, 800];
const ABOVE: f64 = 0.006;
const ABOVE_DEFAULT_TARGET: f64 = 0.0045;
const ABOVE_SENT: f64 = 0.0045;
const ABOVE_SENT_TRACKS: [usize; 3] = [600, 800, 1000];

const TARGETS: [(usize, i64); 7] = [
    (600, 205633),
    (700, 198100),
    (800, 195617),
    (900, 189600),
    (1000, 189800),
    (2000, 153568),
    (3000, 137888),
];

#[rustfmt::skip]
const GAIN: [i64; 32] = [83450, 53889, 41417, 29114, 24146, 18989, 15405, 13879, 13508, 13297, 12344, 11160, 10457, 10297, 8711, 8585, 8280, 8062, 8062, 5208, 5150, 5150, 4578, 4578, 4218, 4197, 3669, 3362, 1943, 1943, 1434, 0];

#[rustfmt::skip]
const GAIN_P99: [(usize, [i64; 32]); 5] = [
    (600, [69021, 39098, 29264, 29264, 22321, 16344, 13957, 13957, 12114, 10781, 10781, 10174, 9302, 8004, 8004, 6997, 6119, 6119, 5244, 4055, 3785, 3785, 3414, 3140, 3140, 2193, 1930, 1169, 1169, 962, 579, 579]),
    (700, [69441, 38332, 38332, 23896, 18276, 18276, 14619, 12466, 12466, 10599, 10191, 10191, 9028, 7483, 7483, 6028, 5514, 5514, 4051, 3343, 3343, 3164, 2529, 2529, 2023, 1831, 1831, 1079, 942, 942, 547, 547]),
    (800, [75957, 45537, 30024, 22809, 18615, 14722, 12520, 10519, 9945, 8960, 8960, 7716, 7601, 6414, 5796, 5156, 4697, 4234, 4078, 3742, 2998, 2998, 2646, 2381, 1714, 1538, 1154, 671, 580, 510, 420, 420]),
    (900, [74319, 48188, 32337, 25117, 20620, 16982, 14216, 12784, 11061, 10107, 10107, 9039, 8038, 7381, 6867, 6171, 5886, 5293, 4598, 4297, 3961, 3961, 3420, 3173, 2381, 2088, 1597, 1435, 1119, 803, 528, 528]),
    (1000, [76638, 44447, 30298, 22243, 18352, 14909, 12783, 11583, 10547, 9646, 8643, 7927, 7614, 7042, 6437, 5578, 4752, 4190, 3832, 3745, 3170, 2863, 2434, 1828, 1495, 1493, 1356, 1143, 925, 542, 374, 374]),
];

pub struct Stopping {
    progress: Progress,
    nodes: usize,
    target: f64,
    baseline: f64,
    stop_cost: i64,
    recent: [i64; 4],
    rescue_cost: i64,
    giveup_quality: f64,
    giveup_quality_late: f64,
    gain: &'static [i64; 32],
    enable_giveup: bool,
    automatic: bool,
}

impl Stopping {
    pub fn new(challenge: &Challenge, hyperparameters: &Option<Map<String, Value>>) -> Option<Self> {
        let hp = |key: &str| hyperparameters.as_ref().and_then(|m| m.get(key)).and_then(Value::as_f64);
        if hp("early_stop") == Some(0.0) {
            return None;
        }
        let &(track, target_ppm) = TARGETS
            .iter()
            .min_by_key(|t| (t.0 as i64 - challenge.num_nodes as i64).abs())?;
        let target = hp("target_quality").map_or(target_ppm as f64 / 1e6, |t| if t > 1.0 { t / 1e6 } else { t });
        let default_search = hyperparameters
            .as_ref()
            .map_or(true, |m| m.keys().all(|k| k == "target_quality" || k == "early_stop"));
        let gain = if default_search {
            &GAIN_P99.iter().min_by_key(|t| (t.0 as i64 - challenge.num_nodes as i64).abs())?.1
        } else {
            &GAIN
        };
        let sent = default_search && (hp("target_quality").is_some() || challenge.num_nodes == 600);
        let enable_giveup = challenge.num_nodes < 2000;
        let above = if !enable_giveup {
            if track == 3000 { ABOVE_SENT } else { ABOVE }
        } else if !default_search {
            ABOVE
        } else if !sent {
            ABOVE_DEFAULT_TARGET
        } else if ABOVE_SENT_TRACKS.contains(&track) {
            ABOVE_SENT
        } else {
            ABOVE
        };
        let automatic = default_search && hp("target_quality").is_none();
        let above = match (track, hp("target_quality")) {
            (600, _) if automatic => 0.0014,
            (800 | 3000, _) if automatic => 0.0009,
            (1000, _) if automatic => 0.0007,
            (2000, _) if automatic => 0.0022,
            (600, _) if default_search => 0.0018,
            (800, _) if default_search => 0.004,
            (1000, _) if default_search => 0.0009,
            (2000, None) => 0.005,
            (2000, Some(_)) => 0.0085,
            (3000, None) => 0.001,
            (3000, Some(_)) => 0.0026,
            _ => above,
        };
        let baseline = baseline_distance(challenge) as f64;
        let rescue_margin = if track == 3000 { 0.003 } else { 0.006 };
        Some(Self {
            nodes: challenge.num_nodes,
            target,
            progress: Progress::new(challenge.num_nodes, baseline, default_search),
            baseline,
            recent: [0; 4],
            stop_cost: (baseline * (1.0 - target - above)).floor() as i64,
            rescue_cost: (baseline * (1.0 - target + rescue_margin)).floor() as i64,
            giveup_quality: target - if sent { BELOW_SENT } else { BELOW },
            giveup_quality_late: target - if sent {
                BELOW_SENT
            } else if default_search && LATE_TRACKS.contains(&track) {
                BELOW_DEFAULT_TARGET_LATE
            } else {
                BELOW
            },
            gain,
            enable_giveup,
            automatic,
        })
    }

    fn gap(&self, cost: i64) -> i64 {
        ((self.target + cost as f64 / self.baseline - 1.0) * 1e6).round() as i64
    }

    pub(super) fn unlikely(&self, cost: i64, done: usize, last_gain: i64) -> bool {
        let gain = (last_gain as f64 * 1e6 / self.baseline).round() as i64;
        progress::unlikely(self.nodes, done, self.gap(cost), gain)
    }

    fn small_default(&self) -> bool {
        self.automatic && matches!(self.nodes, 600 | 800 | 1000)
    }

    pub(super) fn finish_remote(&self, cost: i64) -> bool {
        self.automatic && self.nodes == 2000 && self.gap(cost) > 10_000
    }

    pub(super) fn clear_cap(&self, cost: i64) -> u64 {
        if !self.automatic {
            return 0;
        }
        let (margin, cap) = match self.nodes {
            600 => (3000, 16),
            800 => (3500, 24),
            1000 => (2200, 36),
            2000 => (4000, 32),
            3000 => (2500, 90),
            _ => return 0,
        };
        if (0..margin).contains(&-self.gap(cost)) {
            cap * 1_000_000_000
        } else {
            0
        }
    }

    pub(super) fn extend(&self, cost: i64, extra: usize, stalls: usize) -> bool {
        let gap = self.gap(cost);
        if self.small_default() && extra >= 2 && stalls > 0 && gap > 1000 {
            return false;
        }
        !self.reached_target(cost) && progress::extend(self.nodes, gap, extra, stalls)
    }

    pub(super) fn try_relocations(&self, cost: i64) -> bool {
        self.small_default() && !self.reached_target(cost) && self.gap(cost) <= 2500
    }

    pub(super) fn retry_slice(&self, cost: i64, stalled: bool) -> u64 {
        if !self.small_default() {
            return 0;
        }
        let slice = match self.nodes {
            600 => 12_000_000_000,
            800 => 18_000_000_000,
            _ => 24_000_000_000,
        };
        match self.gap(cost) {
            1..=2000 => slice,
            2001..=6000 if !stalled => slice / 2,
            _ => 0,
        }
    }

    pub(super) fn repartition(&self, cost: i64, last_gain: i64) -> bool {
        self.can_rescue(cost) && last_gain as f64 <= 0.00075 * self.baseline
    }

    pub(super) fn group_goal(&self, cost: i64, seed: i64) -> i64 {
        if self.nodes < 600 {
            return 0;
        }
        seed.saturating_sub(cost.saturating_sub(self.stop_cost)).max(0)
    }

    pub fn reached_target(&self, cost: i64) -> bool {
        cost <= self.stop_cost
    }

    pub fn can_rescue(&self, cost: i64) -> bool {
        !self.reached_target(cost) && cost <= self.rescue_cost
    }

    pub(super) fn near_line(&self, cost: i64) -> bool {
        !self.reached_target(cost) && (-3_000..=3_000).contains(&self.gap(cost))
    }

    pub(super) fn recovery_budget(&self, cost: i64) -> u64 {
        if !self.automatic {
            return 0;
        }
        let limit = match self.nodes {
            600 => 150,
            800 => 200,
            1000 => 240,
            2000 => 320,
            3000 => 240,
            _ => return 0,
        };
        match self.gap(cost) {
            1501.. if self.small_default() => 0,
            1..=3000 => limit * 1_000_000_000,
            3001..=6000 => limit * 500_000_000,
            _ => 0,
        }
    }

    pub(super) fn refinement_rounds(&self, cost: i64) -> usize {
        let gap = self.gap(cost);
        if self.small_default() && gap > 2500 {
            return 0;
        }
        progress::refinement_rounds(self.nodes, gap)
    }

    fn projected_miss(&mut self, cost: i64, done: usize, total: usize) -> bool {
        let small = self.small_default();
        if done >= total || !(small || matches!(self.nodes, 1000 | 3000)) {
            return false;
        }
        let width = self.recent.len();
        let slot = &mut self.recent[done % width];
        let past = *slot;
        *slot = cost;
        if past < cost || done < width {
            return false;
        }
        let late = done * 5 >= total * 3;
        let gain = (past - cost) as f64 / width as f64;
        let remaining = gain * (total - done + width) as f64;
        if small {
            let slack = if self.nodes == 1000 { 1250.0 } else { 1750.0 };
            return late && self.gap(cost) as f64 > slack + remaining * 2.0 * 1e6 / self.baseline;
        }
        if done < 20 || !(late || (self.nodes == 3000 && done * 2 >= total)) {
            return false;
        }
        let projected = remaining * 1.5;
        if self.nodes == 3000 {
            let slack = if late { 1_500.0 } else { 2_000.0 };
            return self.gap(cost) as f64 > slack + projected * 1e6 / self.baseline;
        }
        (cost - self.stop_cost) as f64 > projected + 0.0035 * self.baseline
    }

    pub fn settled(&mut self, cost: i64, done: usize, total: usize) -> bool {
        if self.reached_target(cost) || self.projected_miss(cost, done, total) {
            return true;
        }
        if done >= total || !self.enable_giveup {
            return false;
        }
        let original_gain = self.gain[done * self.gain.len() / total];
        let gain = self.progress.bound(cost, done, total).map_or(original_gain, |g| g.min(original_gain)) as f64 / 1e6;
        let quality = 1.0 - cost as f64 / self.baseline;
        let giveup_quality = if done * 4 >= total { self.giveup_quality_late } else { self.giveup_quality };
        quality + SCALE * gain < giveup_quality
    }
}
