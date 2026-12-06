use tig_challenges::vehicle_routing::{Challenge, Solution};

#[derive(Clone, Copy)]
struct Block {
    route: usize,
    start: usize,
    len: usize,
    first: usize,
    last: usize,
    load: i32,
}

#[derive(Clone, Copy)]
struct Replacement {
    delta: i32,
    slot: u16,
    reversed: bool,
}

const UNAVAILABLE: Replacement = Replacement { delta: i32::MAX, slot: 0, reversed: false };

fn local_neighbors(c: &Challenge) -> Vec<Vec<usize>> {
    c.distance_matrix.iter().enumerate().map(|(i, row)| {
        let mut ids: Vec<usize> = (1..row.len()).filter(|&j| j != i).collect();
        let size = 32.min(ids.len());
        if size < ids.len() { ids.select_nth_unstable_by_key(size, |&j| (row[j], j)); }
        ids.truncate(size);
        ids
    }).collect()
}

fn enumerate(c: &Challenge, routes: &[Vec<usize>]) -> (Vec<Block>, Vec<Vec<usize>>, Vec<i32>) {
    let mut blocks = Vec::new();
    let mut containing = vec![Vec::new(); c.num_nodes];
    let mut loads = Vec::new();
    for (rid, r) in routes.iter().enumerate() {
        loads.push(r.iter().map(|&v| c.demands[v]).sum());
        for i in 1..r.len()-1 {
            for len in 1..=2.min(r.len()-1-i) {
                let id = blocks.len();
                let first = r[i];
                let last = r[i+len-1];
                blocks.push(Block {route:rid,start:i,len,first,last,
                    load:r[i..i+len].iter().map(|&v|c.demands[v]).sum()});
                containing[first].push(id);
                if first != last { containing[last].push(id); }
            }
        }
    }
    (blocks, containing, loads)
}

fn windows(c:&Challenge,r:&[usize]) -> (Vec<i32>,Vec<i32>) {
    let mut early=vec![0;r.len()];
    let mut late=vec![0;r.len()];
    late[r.len()-1]=c.due_times[0];
    for i in 1..r.len() {
        let u=r[i-1]; let v=r[i];
        early[i]=(early[i-1]+if u==0 {0}else{c.service_time}+c.distance_matrix[u][v]).max(c.ready_times[v]);
    }
    for i in (0..r.len()-1).rev() {
        let u=r[i]; let v=r[i+1];
        late[i]=c.due_times[u].min(late[i+1]-c.distance_matrix[u][v]-if u==0 {0}else{c.service_time});
    }
    (early,late)
}

fn best_replacement(c:&Challenge,r:&[usize],early:&[i32],late:&[i32],incoming:Block,removed_cost:i32)->Replacement {
    let mut best=UNAVAILABLE;
    for rev in 0..incoming.len {
        let (first,last)=if rev==0 {(incoming.first,incoming.last)}else{(incoming.last,incoming.first)};
        let middle=c.distance_matrix[first][last];
        for (slot,e) in r.windows(2).enumerate() {
            let u=e[0]; let v=e[1];
            let delta=c.distance_matrix[u][first]+middle+c.distance_matrix[last][v]-c.distance_matrix[u][v]-removed_cost;
            if delta>=best.delta {continue;}
            let departure=early[slot]+if u==0 {0}else{c.service_time};
            let first_time=(departure+c.distance_matrix[u][first]).max(c.ready_times[first]);
            if first_time>c.due_times[first] {continue;}
            let last_time=if first==last {first_time}else{(first_time+c.service_time+middle).max(c.ready_times[last])};
            if last_time>c.due_times[last] || last_time+c.service_time+c.distance_matrix[last][v]>late[slot+1] {continue;}
            best=Replacement { delta,slot:(slot+1) as u16,reversed:rev!=0 };
        }
    }
    best
}

pub fn improve(c:&Challenge,seed:&Solution)->Solution {
    let near=local_neighbors(c);
    let mut result=seed.clone();
    for _ in 0..8 {
        let routes=&result.routes;
        let (blocks,containing,loads)=enumerate(c,routes);
        let size=blocks.len();
        if size==0 {break;}
        let mut edges=vec![UNAVAILABLE;size*size];
        let mut promising=vec![Vec::new();size];
        let mut visited=vec![usize::MAX;size];
        for (i,b) in blocks.iter().enumerate() {
            let old=&routes[b.route];
            let after=b.start+b.len;
            let (left,right)=(old[b.start-1],old[after]);
            let removed=c.distance_matrix[left][b.first]+c.distance_matrix[b.first][b.last]+
                c.distance_matrix[b.last][right]-c.distance_matrix[left][right];
            let mut rest=old.clone();
            rest.drain(b.start..after);
            let (early,late)=windows(c,&rest);
            for &anchor in &[b.first,b.last,left,right] {
                if anchor==0 {continue;}
                for &customer in &near[anchor] {
                    for &j in &containing[customer] {
                        if visited[j]==i {continue;}
                        visited[j]=i;
                        let z=blocks[j];
                        if z.route==b.route || loads[b.route]-b.load+z.load>c.max_capacity {continue;}
                        let e=best_replacement(c,&rest,&early,&late,z,removed);
                        if e.delta!=i32::MAX {
                            edges[i*size+j]=e;
                            promising[i].push(j);
                        }
                    }
                }
            }
            let list=&mut promising[i];
            if list.len()>24 {
                list.select_nth_unstable_by_key(24,|&j|(edges[i*size+j].delta,j));
                list.truncate(24);
            }
        }
        let mut moves=Vec::new();
        for i in 0..size {
            let mut best=(0,[i,i,i],0);
            for &j in &promising[i] {
                let a=edges[i*size+j].delta;
                let back=edges[j*size+i].delta;
                if back!=i32::MAX && a+back<best.0 {best=(a+back,[i,j,i],2);}
                for &k in &promising[j] {
                    if blocks[k].route==blocks[i].route {continue;}
                    let back=edges[k*size+i].delta;
                    if back==i32::MAX {continue;}
                    let change=a+edges[j*size+k].delta+back;
                    if change<best.0 {best=(change,[i,j,k],3);}
                }
            }
            if best.0<0 {moves.push(best);}
        }
        if moves.is_empty(){break;}
        moves.sort_unstable();
        let mut used=vec![false;routes.len()];
        for (_,cycle,count) in moves {
            let cycle=&cycle[..count];
            if cycle.iter().any(|&i|used[blocks[i].route]) {continue;}
            for h in 0..count {
                let i=cycle[h];let j=cycle[(h+1)%count];
                let b=blocks[i];let donor=blocks[j];let e=edges[i*size+j];
                let r=&mut result.routes[b.route];
                r.drain(b.start..b.start+b.len);
                let slot=e.slot as usize;
                let (f,l)=if e.reversed{(donor.last,donor.first)}else{(donor.first,donor.last)};
                r.insert(slot,f);
                if donor.len==2 {r.insert(slot+1,l);}
                used[b.route]=true;
            }
        }
    }
    result
}
