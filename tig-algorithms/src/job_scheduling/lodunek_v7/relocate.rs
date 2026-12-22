use super::super::fuel_left;
use tig_challenges::job_scheduling::{Challenge, Solution};

#[derive(Default)]
struct Task {
    before: usize,
    after: usize,
    fastest: u32,
    choices: Vec<(usize, u32)>,
}

#[derive(Clone)]
struct Order {
    rows: Vec<Vec<usize>>,
    machine: Vec<Option<usize>>,
    time: Vec<u32>,
}

impl Order {
    fn from_schedule(c: &Challenge, seed: &Solution) -> Option<(Vec<Task>, Self)> {
        let mut tasks = vec![Task::default()];
        let mut rows = vec![Vec::new(); c.num_machines];
        let mut machine = vec![None];
        let mut time = vec![0];
        let mut total = 0u32;
        let mut jobs = seed.job_schedule.iter();
        for (&count, route) in c.jobs_per_product.iter().zip(&c.product_processing_times) {
            for _ in 0..count {
                let row = jobs.next()?;
                if row.len() != route.len() {
                    return None;
                }
                for (step, (&(m, start), choices)) in row.iter().zip(route).enumerate() {
                    let id = tasks.len();
                    let mut options: Vec<_> = choices.iter().map(|(&k, &t)| (k, t)).collect();
                    if options.iter().any(|&(k, t)| k >= rows.len() || t == 0) {
                        return None;
                    }
                    options.sort_unstable_by_key(|&(k, t)| (t, k));
                    total = total.checked_add(options.last()?.1)?;
                    tasks.push(Task {
                        before: if step == 0 { 0 } else { id - 1 },
                        after: if step + 1 == route.len() { 0 } else { id + 1 },
                        fastest: options[0].1,
                        choices: options,
                    });
                    time.push(*choices.get(&m)?);
                    machine.push(Some(m));
                    rows[m].push((start, id));
                }
            }
        }
        if jobs.next().is_some() || total > u32::MAX / 3 || total == 0 {
            return None;
        }
        let rows = rows
            .into_iter()
            .map(|mut row| {
                row.sort_unstable();
                row.into_iter().map(|(_, id)| id).collect()
            })
            .collect();
        Some((
            tasks,
            Self {
                rows,
                machine,
                time,
            },
        ))
    }

    fn release(&mut self, tasks: &[Task], id: usize) -> Option<()> {
        let row = &mut self.rows[self.machine[id].take()?];
        row.remove(row.iter().position(|&v| v == id)?);
        self.time[id] = tasks[id].fastest;
        Some(())
    }
}

#[derive(Clone, Default)]
struct Label {
    previous: usize,
    next: usize,
    end: u32,
    tail: u32,
    from_focus: bool,
    to_focus: bool,
    pending: u8,
}

struct Labels {
    nodes: Vec<Label>,
    topo: Vec<usize>,
}

impl Labels {
    fn new(n: usize) -> Self {
        Self {
            nodes: vec![Label::default(); n],
            topo: Vec::with_capacity(n),
        }
    }

    fn refresh(&mut self, tasks: &[Task], order: &Order, focus: usize) -> Option<u32> {
        self.topo.clear();
        let nodes = &mut self.nodes;
        nodes.fill(Label::default());
        for row in &order.rows {
            for pair in row.windows(2) {
                nodes[pair[0]].next = pair[1];
                nodes[pair[1]].previous = pair[0];
            }
        }
        for i in 1..tasks.len() {
            nodes[i].pending = u8::from(nodes[i].previous != 0) + u8::from(tasks[i].before != 0);
            if nodes[i].pending == 0 {
                self.topo.push(i);
            }
        }
        let mut span = 0;
        let mut cursor = 0;
        while cursor < self.topo.len() {
            let i = self.topo[cursor];
            cursor += 1;
            let j = tasks[i].before;
            let p = nodes[i].previous;
            nodes[i].end = nodes[j].end.max(nodes[p].end) + order.time[i];
            nodes[i].from_focus = i == focus || nodes[j].from_focus || nodes[p].from_focus;
            span = span.max(nodes[i].end);
            for v in [tasks[i].after, nodes[i].next] {
                if v != 0 {
                    nodes[v].pending -= 1;
                    if nodes[v].pending == 0 {
                        self.topo.push(v);
                    }
                }
            }
        }
        if cursor + 1 != tasks.len() {
            return None;
        }
        for &i in self.topo.iter().rev() {
            let j = tasks[i].after;
            let q = nodes[i].next;
            nodes[i].tail = nodes[j].tail.max(nodes[q].tail) + order.time[i];
            nodes[i].to_focus = i == focus || nodes[j].to_focus || nodes[q].to_focus;
        }
        Some(span)
    }

    fn through(&self, task: &Task, time: u32, left: usize, right: usize) -> Option<u32> {
        let nodes = &self.nodes;
        if nodes[left].from_focus || nodes[right].to_focus {
            return None;
        }
        Some(
            nodes[left].end.max(nodes[task.before].end)
                + time
                + nodes[right].tail.max(nodes[task.after].tail),
        )
    }

    fn critical(&self, tasks: &[Task], order: &Order, span: u32, rank: usize) -> Option<usize> {
        let mut choices = Vec::new();
        for &i in &self.topo {
            let node = &self.nodes[i];
            if order.machine[i].is_none() || node.end + node.tail != span + order.time[i] {
                continue;
            }
            let saving = order.time[i] - tasks[i].fastest;
            let wait = node.end - order.time[i] - self.nodes[tasks[i].before].end;
            let hold = node.tail - order.time[i] - self.nodes[tasks[i].after].tail;
            let removable = saving + (wait + hold).min(order.time[i]);
            if removable != 0 {
                choices.push((removable, order.time[i], i));
            }
        }
        if choices.is_empty() {
            return None;
        }
        let k = rank % choices.len();
        Some(choices.select_nth_unstable_by(k, |a, b| b.cmp(a)).1 .2)
    }

    fn blocker(&self, task: &Task, order: &Order, target: u32, rank: usize) -> Option<usize> {
        let mut choices = Vec::new();
        for &(m, time) in &task.choices {
            for &i in &order.rows[m] {
                let node = &self.nodes[i];
                if let Some(bound) = self.through(task, time, node.previous, node.next) {
                    if bound < target {
                        let pressure = node.end + node.tail - order.time[i];
                        choices.push((bound, pressure, i));
                    }
                }
            }
        }
        if choices.is_empty() {
            return None;
        }
        let k = rank % choices.len().min(6);
        Some(choices.select_nth_unstable(k).1 .2)
    }
}

struct Branches {
    labels: Labels,
    target: u32,
    visits: usize,
    reserve: u64,
}

impl Branches {
    fn insert(&mut self, tasks: &[Task], order: &mut Order, pending: &[usize]) -> Option<u32> {
        if self.visits == 0 || fuel_left() <= self.reserve {
            return None;
        }
        self.visits -= 1;
        let i = pending.first().copied().unwrap_or(0);
        let span = self.labels.refresh(tasks, order, i)?;
        if span >= self.target {
            return None;
        }
        if pending.is_empty() {
            return Some(span);
        }
        let mut gaps = Vec::new();
        for &(m, time) in &tasks[i].choices {
            let row = &order.rows[m];
            let mut left = 0;
            for (at, right) in row.iter().copied().chain(std::iter::once(0)).enumerate() {
                if let Some(bound) = self.labels.through(&tasks[i], time, left, right) {
                    if bound < self.target {
                        gaps.push((bound, time, m, at));
                    }
                }
                left = right;
            }
        }
        if gaps.len() > 6 {
            gaps.select_nth_unstable(6);
            gaps.truncate(6);
        }
        gaps.sort_unstable();
        for (_, time, m, at) in gaps {
            order.machine[i] = Some(m);
            order.time[i] = time;
            order.rows[m].insert(at, i);
            if let Some(better) = self.insert(tasks, order, &pending[1..]) {
                return Some(better);
            }
            order.rows[m].remove(at);
            order.time[i] = tasks[i].fastest;
            order.machine[i] = None;
            if self.visits == 0 || fuel_left() <= self.reserve {
                break;
            }
        }
        None
    }
}

pub(super) fn repair(
    challenge: &Challenge,
    mut seed: Solution,
    original: u32,
    rounds: usize,
    high: bool,
    reserve: u64,
) -> Option<(u32, Solution)> {
    let (tasks, mut best) = Order::from_schedule(challenge, &seed)?;
    let mut base = Labels::new(tasks.len());
    let span = base.refresh(&tasks, &best, 0)?;
    let mut search = Branches {
        labels: Labels::new(tasks.len()),
        target: span,
        visits: 0,
        reserve,
    };
    let mut stale = 0;
    let mut trial = best.clone();
    for round in 0..rounds {
        if fuel_left() <= reserve {
            break;
        }
        let Some(first) = base.critical(&tasks, &best, search.target, stale) else {
            break;
        };
        stale += 1;
        trial.clone_from(&best);
        trial.release(&tasks, first)?;
        let mut released = vec![first];
        let depth = if high { 2 + round % 3 } else { 2 + round % 5 };
        while released.len() < depth && fuel_left() > reserve {
            let focus = *released.last()?;
            let current = search.labels.refresh(&tasks, &trial, focus)?;
            let rank = round / 4 + released.len() - 1;
            let candidate = if current < search.target && round % 5 != 4 {
                search
                    .labels
                    .blocker(&tasks[focus], &trial, search.target, rank)
            } else {
                None
            };
            let Some(next) =
                candidate.or_else(|| search.labels.critical(&tasks, &trial, current, rank))
            else {
                break;
            };
            trial.release(&tasks, next)?;
            released.push(next);
        }
        if !high && round % 3 != 0 {
            released.sort_by_key(|&i| tasks[i].choices.len());
        }
        search.visits = if high { 16 } else { 36 };
        if let Some(new_span) = search.insert(&tasks, &mut trial, &released) {
            core::mem::swap(&mut trial, &mut best);
            core::mem::swap(&mut base, &mut search.labels);
            search.target = new_span;
            stale = 0;
        }
    }
    if search.target >= original {
        return None;
    }
    for (offset, slot) in seed.job_schedule.iter_mut().flatten().enumerate() {
        let i = offset + 1;
        *slot = (best.machine[i]?, base.nodes[i].end - best.time[i]);
    }
    Some((search.target, seed))
}
