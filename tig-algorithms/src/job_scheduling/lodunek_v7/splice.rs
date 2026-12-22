use anyhow::Result;
use tig_challenges::job_scheduling::{Challenge, Solution};

#[derive(Clone, Copy)]
struct Window {
    machine: usize,
    start: usize,
    end: usize,
}

struct Shop {
    durations: Vec<u32>,
    job_arcs: Vec<(usize, usize)>,
    rows: Vec<Vec<usize>>,
    successors: Vec<Vec<usize>>,
    count: Vec<usize>,
    order: Vec<usize>,
    head: Vec<u32>,
    tail: Vec<u32>,
}

impl Shop {
    fn load(c: &Challenge, seed: &Solution) -> Option<Self> {
        let mut durations = Vec::new();
        let mut job_arcs = Vec::new();
        let mut queues = vec![Vec::new(); c.num_machines];
        let mut jobs = seed.job_schedule.iter();
        let mut total = 0u32;
        for (i, route) in c.product_processing_times.iter().enumerate() {
            for _ in 0..*c.jobs_per_product.get(i)? {
                let row = jobs.next()?;
                if row.len() != route.len() {
                    return None;
                }
                for (step, (&(m, start), op)) in row.iter().zip(route).enumerate() {
                    let id = durations.len();
                    let time = *op.get(&m)?;
                    if time == 0 || op.len() != 1 {
                        return None;
                    }
                    total = total.checked_add(time)?;
                    queues.get_mut(m)?.push((start, id));
                    durations.push(time);
                    if step != 0 {
                        job_arcs.push((id - 1, id));
                    }
                }
            }
        }
        if jobs.next().is_some() || total == 0 || total > u32::MAX / 4 {
            return None;
        }
        let rows = queues
            .into_iter()
            .map(|mut row| {
                row.sort_unstable();
                row.into_iter().map(|(_, id)| id).collect()
            })
            .collect();
        let n = durations.len();
        Some(Self {
            durations,
            job_arcs,
            rows,
            successors: (0..n).map(|_| Vec::with_capacity(2)).collect(),
            count: vec![0; n],
            order: Vec::with_capacity(n),
            head: vec![0; n],
            tail: vec![0; n],
        })
    }

    fn relax(&mut self, windows: &[Window]) {
        let edges = &mut self.successors;
        for row in edges.iter_mut() {
            row.clear();
        }
        for &(a, b) in &self.job_arcs {
            edges[a].push(b);
        }
        for (machine, row) in self.rows.iter().enumerate() {
            let window = windows.iter().find(|w| w.machine == machine);
            for i in 1..row.len() {
                if let Some(w) = window {
                    if i == w.start {
                        edges[row[i - 1]].extend_from_slice(&row[w.start..w.end]);
                        continue;
                    }
                    if i == w.end {
                        for &id in &row[w.start..w.end] {
                            edges[id].push(row[i]);
                        }
                        continue;
                    }
                    if w.start < i && i < w.end {
                        continue;
                    }
                }
                edges[row[i - 1]].push(row[i]);
            }
        }
    }

    fn propagate(&mut self) -> Option<u32> {
        self.head.fill(0);
        self.tail.fill(0);
        self.count.fill(0);
        self.order.clear();
        for &next in self.successors.iter().flatten() {
            self.count[next] += 1;
        }
        self.order
            .extend((0..self.count.len()).filter(|&i| self.count[i] == 0));
        let mut span = 0;
        let mut cursor = 0;
        while cursor < self.order.len() {
            let id = self.order[cursor];
            cursor += 1;
            let end = self.head[id] + self.durations[id];
            span = span.max(end);
            for &v in &self.successors[id] {
                self.head[v] = self.head[v].max(end);
                self.count[v] -= 1;
                if self.count[v] == 0 {
                    self.order.push(v);
                }
            }
        }
        if self.order.len() != self.count.len() {
            return None;
        }
        for &id in self.order.iter().rev() {
            for &v in &self.successors[id] {
                self.tail[id] = self.tail[id].max(self.tail[v] + self.durations[v]);
            }
        }
        Some(span)
    }

    fn ordered_span(&self, a: usize, b: usize) -> u32 {
        self.head[a] + self.durations[a] + self.durations[b] + self.tail[b]
    }

    fn release(&self, windows: &[Window], span: u32, trial: usize) -> Option<Window> {
        let mut candidates = Vec::new();
        for (machine, row) in self.rows.iter().enumerate() {
            if windows.iter().any(|w| w.machine == machine) {
                continue;
            }
            for i in 1..row.len() {
                let (a, b) = (row[i - 1], row[i]);
                if self.ordered_span(a, b) == span {
                    let key = self.ordered_span(b, a);
                    candidates.push((key, machine, i));
                }
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_unstable();
        let offset = trial / (windows.len() + 1);
        let (_, machine, i) = candidates[offset % candidates.len()];
        let length = self.rows[machine].len();
        let width = (3 + trial % 3).min(length);
        let start = i
            .saturating_sub(1 + ((trial / 3) % (width - 1)))
            .min(length - width);
        Some(Window {
            machine,
            start,
            end: start + width,
        })
    }

    fn conflict(&self, windows: &[Window]) -> Option<(usize, usize)> {
        let mut conflict = None;
        for w in windows {
            let row = &self.rows[w.machine][w.start..w.end];
            for (pos, &a) in row.iter().enumerate() {
                for &b in &row[pos + 1..] {
                    if self.head[a] + self.durations[a] <= self.head[b]
                        || self.head[b] + self.durations[b] <= self.head[a]
                    {
                        continue;
                    }
                    let (ab, ba) = (self.ordered_span(a, b), self.ordered_span(b, a));
                    let key = (
                        ab.max(ba),
                        ab.min(ba),
                        if ab < ba { (a, b) } else { (b, a) },
                    );
                    if conflict.is_none_or(|best| key > best) {
                        conflict = Some(key);
                    }
                }
            }
        }
        conflict.map(|(_, _, pair)| pair)
    }

    fn branch(&mut self, windows: &[Window], target: u32, nodes: &mut usize, stop: u64) -> bool {
        if *nodes == 0 || super::fuel_left() <= stop {
            return false;
        }
        *nodes -= 1;
        if self.propagate().is_none_or(|span| span > target) {
            return false;
        }
        let Some((a, b)) = self.conflict(windows) else {
            return true;
        };
        let bounds = [
            (a, b, self.ordered_span(a, b)),
            (b, a, self.ordered_span(b, a)),
        ];
        for (u, v, bound) in bounds {
            if bound > target {
                continue;
            }
            self.successors[u].push(v);
            let ok = self.branch(windows, target, nodes, stop);
            self.successors[u].pop();
            if ok {
                return true;
            }
        }
        false
    }

    fn attempt(&mut self, target: u32, trial: usize, stop: u64) -> bool {
        let mut windows = Vec::with_capacity(6);
        loop {
            if super::fuel_left() <= stop {
                return false;
            }
            self.relax(&windows);
            let Some(span) = self.propagate() else {
                return false;
            };
            if span <= target {
                return self.branch(&windows, target, &mut 64, stop);
            }
            if windows.len() >= 6 {
                return false;
            }
            let Some(window) = self.release(&windows, span, trial) else {
                return false;
            };
            windows.push(window);
        }
    }

    fn write(&self, seed: &Solution) -> Solution {
        let mut result = seed.clone();
        for ((_, start), &time) in result.job_schedule.iter_mut().flatten().zip(&self.head) {
            *start = time;
        }
        result
    }
}

fn deadline(span: u32, reference: u32, lower: u32, trial: usize) -> Option<u32> {
    if reference == 0 || span <= lower {
        return None;
    }
    let gain = u64::from(reference.saturating_sub(span)) * 1_000_000 / u64::from(reference);
    if !(83_000..=111_000).contains(&gain) {
        return None;
    }
    let exact = [97_232u64, 105_359, 107_859]
        .into_iter()
        .map(|q| (u64::from(reference) * (2_000_001 - 2 * q) / 2_000_000) as u32)
        .find(|&t| lower <= t && t < span && u64::from(span - t) * 400 <= u64::from(reference));
    Some(if trial % 3 == 0 {
        exact.unwrap_or(span - 1)
    } else {
        span - 1
    })
}

pub(super) fn refine(
    c: &Challenge,
    seed: &Solution,
    reference: u32,
    lower: u32,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let mut span = c.evaluate_makespan(seed)?;
    if deadline(span, reference, lower, 0).is_none() {
        return Ok(());
    }
    let entry = super::fuel_left();
    let stop = entry.saturating_sub(600_000_000).max(300_000_000);
    let Some(mut shop) = Shop::load(c, seed) else {
        return Ok(());
    };
    for trial in 0..18 {
        let Some(target) = deadline(span, reference, lower, trial) else {
            break;
        };
        if super::fuel_left() <= stop {
            break;
        }
        if shop.attempt(target, trial, stop) {
            let candidate = shop.write(seed);
            if let Ok(next) = c.evaluate_makespan(&candidate) {
                if next <= target {
                    save(&candidate)?;
                    span = next;
                    for row in &mut shop.rows {
                        row.sort_unstable_by_key(|&op| shop.head[op]);
                    }
                }
            }
        }
    }
    Ok(())
}
