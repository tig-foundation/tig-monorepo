use rand::{Rng, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use tig_challenges::vehicle_routing::{Challenge, Solution};

fn cost(c: &Challenge, route: &[usize]) -> i32 {
    route.windows(2).map(|e| c.distance_matrix[e[0]][e[1]]).sum()
}

fn feasible(c: &Challenge, r: &[usize]) -> bool {
    let mut departure = 0;
    for edge in r.windows(2) {
        let node = edge[1];
        let arrival = (departure + c.distance_matrix[edge[0]][node]).max(c.ready_times[node]);
        if arrival > c.due_times[node] { return false; }
        departure = arrival + c.service_time;
    }
    true
}

struct Route {
    path: Vec<usize>,
    early: Vec<i32>,
    late: Vec<i32>,
    load: i32,
}

impl Route {
    fn new(c: &Challenge, path: Vec<usize>) -> Self {
        let mut r = Self { path, early: Vec::new(), late: Vec::new(), load: 0 };
        r.refresh(c);
        r
    }

    fn refresh(&mut self, c: &Challenge) {
        let n = self.path.len();
        self.early.resize(n, 0);
        self.late.resize(n, 0);
        self.load = self.path.iter().map(|&v| c.demands[v]).sum();
        self.late[n-1] = c.due_times[0];
        for i in 1..n {
            let (a,b) = (self.path[i-1],self.path[i]);
            let departure = self.early[i-1] + if a==0 {0} else {c.service_time};
            self.early[i] = (departure + c.distance_matrix[a][b]).max(c.ready_times[b]);
        }
        for i in (0..n-1).rev() {
            let (a,b) = (self.path[i],self.path[i+1]);
            let service = if a==0 {0} else {c.service_time};
            self.late[i] = c.due_times[a].min(self.late[i+1]-service-c.distance_matrix[a][b]);
        }
    }

    fn best_gap(&self, c: &Challenge, v: usize) -> (i32,usize) {
        let mut best = (i32::MAX,0);
        if self.load + c.demands[v] > c.max_capacity { return best; }
        for (i,edge) in self.path.windows(2).enumerate() {
            let (a,b) = (edge[0],edge[1]);
            let detour = c.distance_matrix[a][v]+c.distance_matrix[v][b]-c.distance_matrix[a][b];
            if detour >= best.0 { continue; }
            let service = if a==0 {0} else {c.service_time};
            let visit = (self.early[i]+service+c.distance_matrix[a][v]).max(c.ready_times[v]);
            if visit<=c.due_times[v] && visit+c.service_time+c.distance_matrix[v][b]<=self.late[i+1] {
                best = (detour,i+1);
            }
        }
        best
    }
}

fn reorder(c: &Challenge, p: &mut [usize]) {
    for _ in 0..2 {
        let mut reduced=false;
        for i in 1..p.len()-1 {
            for j in i+1..p.len()-1 {
                if c.distance_matrix[p[i-1]][p[j]]+c.distance_matrix[p[i]][p[j+1]]
                    >= c.distance_matrix[p[i-1]][p[i]]+c.distance_matrix[p[j]][p[j+1]] { continue; }
                p[i..=j].reverse();
                if feasible(c,p) { reduced=true; } else { p[i..=j].reverse(); }
            }
        }
        if !reduced { break; }
    }
}

fn fill(c:&Challenge, patch:&mut [Route], pending:&mut Vec<usize>, rng:&mut SmallRng) -> bool {
    let mut gaps:Vec<Vec<_>>=pending.iter().map(|&v|
        patch.iter().map(|r|r.best_gap(c,v)).collect()).collect();
    while !pending.is_empty() {
        let mut selected = (i32::MIN,0,0,0);
        for (i,options) in gaps.iter().enumerate() {
            let mut first = (i32::MAX,0,0);
            let mut second = i32::MAX;
            for (r,&(dist,pos)) in options.iter().enumerate() {
                if dist<first.0 { second=first.0; first=(dist,r,pos); }
                else if dist<second { second=dist; }
            }
            if first.0==i32::MAX { return false; }
            let priority = 4*(second.min(10_000)-first.0)-first.0+rng.gen_range(0..8);
            if priority>selected.0 { selected=(priority,i,first.1,first.2); }
        }
        let (_,i,r,pos)=selected;
        let v=pending.swap_remove(i);gaps.swap_remove(i);
        patch[r].path.insert(pos,v);patch[r].refresh(c);
        for (v,options) in pending.iter().zip(&mut gaps) { options[r]=patch[r].best_gap(c,*v); }
    }
    true
}

pub fn improve(c:&Challenge,seed:&Solution, effort:usize)->Solution {
    let mut rng=SmallRng::from_seed(c.seed);
    let mut best=seed.clone();
    let mut working=best.routes.clone();
    let mut distance: i32 = working.iter().map(|r|cost(c,r)).sum();
    let mut record=distance;
    for step in 0..effort {
        if step%48==0 && distance>record {working.clone_from(&best.routes);distance=record;}
        let anchor_route=rng.gen_range(0..working.len());
        let path=&working[anchor_route];
        let anchor=path[rng.gen_range(1..path.len()-1)];
        let patch_size=(4+step%5).min(working.len());
        let mut scores:Vec<_>=working.iter().enumerate().map(|(id,r)| {
            let nearest=r[1..r.len()-1].iter().map(|&v| c.distance_matrix[anchor][v]).min().unwrap();
            (nearest+rng.gen_range(0..10),id)
        }).collect();
        if scores.len()>patch_size {
            scores.select_nth_unstable(patch_size);scores.truncate(patch_size);
        }
        let mut pending=Vec::new();
        let mut patch=Vec::new();
        let mut before=0;
        for (i,&(_,rid)) in scores.iter().enumerate() {
            let old=&working[rid];before+=cost(c,old);
            let mut p=old.clone();
            if i==0 || rng.gen_ratio(2,3) {
                let count=rng.gen_range(1..=if step%4==0 {6}else{3}).min(p.len()-2);
                let pos=if step%3==0 {rng.gen_range(1..p.len()-1)} else {
                    (1..p.len()-1).min_by_key(|&j| c.distance_matrix[p[j]][anchor]+rng.gen_range(0..12)).unwrap()
                };
                let start=pos.min(p.len()-1-count);
                pending.extend(p.drain(start..start+count));
            }
            patch.push(Route::new(c,p));
        }
        pending.shuffle(&mut rng);
        if !fill(c,&mut patch,&mut pending,&mut rng) {continue;}
        for r in &mut patch {reorder(c,&mut r.path);}
        let after:i32=patch.iter().map(|r|cost(c,&r.path)).sum();
        let next=distance+after-before;
        let tolerance=if step%48<24 {6}else{2};
        if next>=record+tolerance || (next>distance && !rng.gen_ratio(1,3)) {continue;}
        // Keep empty routes out of the working fleet. A later repair can still
        // replace a complete route by first emptying it inside its patch.
        for ((_,rid),r) in scores.into_iter().zip(patch) {working[rid]=r.path;}
        working.retain(|r|r.len()>2);distance=next;
        if distance<record {record=distance;best.routes.clone_from(&working);}
    }
    best
}
