// Reproduce the five deterministic and ten seeded dispatch schedules used for
// the validity threshold. Index the currently released jobs with a bit set.
use super::*;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
struct Task {
    times: [u32; 32],
    routes: Vec<(usize, u32)>,
    work: f64,
}
impl Task {
    fn allowed(&self, now: u32, ends: &[u32; 32], m: usize) -> Option<u32> {
        let p = self.times[m];
        if p == 0
            || self
                .routes
                .iter()
                .any(|&(k, q)| q < p && ends[k].max(now) + q < now + p)
        {
            None
        } else {
            Some(p)
        }
    }
}
pub(super) fn dispatch(c: &Challenge) -> (u32, Solution) {
    let tasks: Vec<Vec<Task>> = c
        .product_processing_times
        .iter()
        .map(|row| {
            row.iter()
                .map(|op| {
                    let mut times = [0; 32];
                    let mut routes = Vec::with_capacity(op.len());
                    let mut fastest = u32::MAX;
                    let mut sum = 0;
                    for (&m, &p) in op {
                        times[m] = p;
                    }
                    for (m, &p) in times.iter().enumerate() {
                        if p > 0 {
                            routes.push((m, p));
                            fastest = fastest.min(p);
                            sum += p;
                        }
                    }
                    let work = 0.7 * (sum as f64 / op.len() as f64) + 0.3 * fastest as f64;
                    Task {
                        times,
                        routes,
                        work,
                    }
                })
                .collect()
        })
        .collect();
    let jobs = c
        .jobs_per_product
        .iter()
        .enumerate()
        .flat_map(|(p, &n)| std::iter::repeat(&tasks[p]).take(n))
        .collect::<Vec<_>>();
    let mut initial = [0f64; 64];
    for (i, route) in jobs.iter().enumerate() {
        initial[i] = route.iter().map(|t| t.work).sum();
    }
    let mut n: usize = jobs.iter().map(|r| r.len()).sum();
    let mut order = SmallRng::from_seed(c.seed);
    let mut winner = Solution {
        job_schedule: Vec::new(),
    };
    let mut best = u32::MAX;
    let total = n;
    let mut list: Vec<(f64, u32, usize, usize)> = Vec::with_capacity(jobs.len());
    let mut idles = Vec::with_capacity(c.num_machines);
    for pass in 0..15usize {
        let (mut draw, rule, k) = if pass < 5 {
            (SmallRng::seed_from_u64(0), pass, 0usize)
        } else {
            (
                SmallRng::seed_from_u64(order.gen()),
                order.gen_range(0..5usize),
                order.gen_range(2..=5usize),
            )
        };
        let mut schedule: Vec<Vec<(usize, u32)>> =
            jobs.iter().map(|r| Vec::with_capacity(r.len())).collect();
        let (mut by_job, mut by_machine, mut remaining) = ([0u32; 64], [0u32; 32], initial);
        let mut now = 0;
        n = total;
        while n > 0 {
            idles.clear();
            idles.extend((0..c.num_machines).filter(|&m| by_machine[m] <= now));
            if k > 0 {
                idles.shuffle(&mut draw);
            }
            let mut ready = 0u64;
            for j in 0..jobs.len() {
                if by_job[j] <= now && schedule[j].len() < jobs[j].len() {
                    ready |= 1u64 << j;
                }
            }
            for &m in &idles {
                if ready == 0 {
                    break;
                }
                list.clear();
                let mut active = ready;
                while active != 0 {
                    let j = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let pos = schedule[j].len();
                    let op = &jobs[j][pos];
                    if let Some(p) = op.allowed(now, &by_machine, m) {
                        let f = op.routes.len();
                        let key = match rule {
                            0 => -remaining[j],
                            1 => -((jobs[j].len() - pos) as f64),
                            2 => f as f64,
                            3 => p as f64,
                            _ => -(p as f64),
                        };
                        list.push((key, p, f, j));
                    }
                }
                if list.is_empty() {
                    continue;
                }
                let (_, p, _, j) = if k == 0 {
                    let mut b = list[0];
                    for &x in &list[1..] {
                        if x.0 < b.0 - 1e-9
                            || (x.0 - b.0).abs() <= 1e-9 && (x.1, x.2, x.3) < (b.1, b.2, b.3)
                        {
                            b = x
                        }
                    }
                    b
                } else {
                    list.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
                    list[draw.gen_range(0..list.len().min(k))]
                };
                ready &= !(1u64 << j);
                remaining[j] = (remaining[j] - jobs[j][schedule[j].len()].work).max(0.);
                schedule[j].push((m, now));
                by_job[j] = now + p;
                by_machine[m] = now + p;
                n -= 1;
            }
            if n > 0 {
                now = by_machine[..c.num_machines]
                    .iter()
                    .copied()
                    .filter(|&t| t > now)
                    .min()
                    .unwrap();
                if now >= best {
                    break;
                }
            }
        }
        if n == 0 {
            let span = *by_job.iter().max().unwrap();
            if span < best {
                best = span;
                winner.job_schedule = schedule;
            }
        }
    }
    (best, winner)
}
