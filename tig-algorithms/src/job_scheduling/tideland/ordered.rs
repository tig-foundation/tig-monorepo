// Use a fixed machine order for the four routes whose solvers inspect the
// operation maps repeatedly. The public challenge and verifier are unchanged.
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use tig_challenges::job_scheduling::{Challenge as Input, Solution};

#[derive(Clone, Debug)]
pub struct Challenge {
    pub seed: [u8; 32],
    pub num_jobs: usize,
    pub num_machines: usize,
    pub num_operations: usize,
    pub jobs_per_product: Vec<usize>,
    pub product_processing_times: Vec<Vec<BTreeMap<usize, u32>>>,
}

impl Challenge {
    pub fn from_input(c: &Input) -> Result<Self> {
        ensure!(c.num_machines <= 32 && c.num_machines > 0);
        ensure!(c.jobs_per_product.iter().sum::<usize>() == c.num_jobs);
        ensure!(c.jobs_per_product.len() == c.product_processing_times.len());
        let mut products = Vec::with_capacity(c.product_processing_times.len());
        for ops in &c.product_processing_times {
            let mut route = Vec::with_capacity(ops.len());
            for raw in ops {
                let mut dense = [0u32; 32];
                for (&machine, &duration) in raw {
                    ensure!(machine < c.num_machines && duration > 0);
                    dense[machine] = duration;
                }
                let mut row = BTreeMap::new();
                for (m, &d) in dense[..c.num_machines].iter().enumerate() {
                    if d != 0 {
                        row.insert(m, d);
                    }
                }
                ensure!(!row.is_empty() && row.len() == raw.len());
                route.push(row);
            }
            products.push(route);
        }
        Ok(Self {
            seed: c.seed,
            num_jobs: c.num_jobs,
            num_machines: c.num_machines,
            num_operations: c.num_operations,
            jobs_per_product: c.jobs_per_product.clone(),
            product_processing_times: products,
        })
    }

    // Check counts, eligibility, precedence and disjoint machine intervals
    // in a fixed order before passing an improvement to the public callback.
    pub fn evaluate_makespan(&self, s: &Solution) -> Result<u32> {
        ensure!(s.job_schedule.len() == self.num_jobs);
        let mut machine = vec![Vec::new(); self.num_machines];
        let mut limit = 0u32;
        let mut plans = s.job_schedule.iter();
        for (ops, &n) in self.product_processing_times.iter().zip(&self.jobs_per_product) {
            for _ in 0..n {
                let row = plans.next().context("Missing job")?;
                ensure!(row.len() == ops.len());
                let mut end = 0;
                for (op, &(m, start)) in ops.iter().zip(row) {
                    ensure!(start >= end);
                    let d = *op.get(&m).context("Machine unavailable")?;
                    end = start.checked_add(d).context("Invalid completion time")?;
                    machine[m].push((start, end));
                }
                limit = limit.max(end);
            }
        }
        ensure!(plans.next().is_none());
        for events in &mut machine {
            events.sort_unstable();
            ensure!(events.windows(2).all(|pair| pair[0].1 <= pair[1].0));
        }
        Ok(limit)
    }
}
