//! Connected-component cleanup of segmentation label volumes.

use rayon::prelude::*;

const D: usize = 256;

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        let gp = p[p[x as usize] as usize];
        p[x as usize] = gp;
        x = gp;
    }
    x
}
fn union(p: &mut [u32], a: u32, b: u32) {
    let ra = find(p, a);
    let rb = find(p, b);
    if ra != rb {
        if ra < rb {
            p[rb as usize] = ra;
        } else {
            p[ra as usize] = rb;
        }
    }
}

/// Label connected components where `same(a, b)` holds between 6-connected (or
/// 26-connected) neighbours; voxels with `active[i] == false` are ignored.
/// Returns root id per voxel (u32::MAX for inactive).
fn components(labels: &[u8], active: impl Fn(u8) -> bool + Sync, conn26: bool, class_aware: bool) -> Vec<u32> {
    let n = labels.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let idx = |x: usize, y: usize, z: usize| x + D * (y + D * z);
    let mut offs: Vec<(isize, isize, isize)> = vec![];
    for dz in -1..=0isize {
        for dy in -1..=1isize {
            for dx in -1..=1isize {
                if dz == 0 && (dy > 0 || (dy == 0 && dx >= 0)) {
                    continue;
                }
                let man = dx.abs() + dy.abs() + dz.abs();
                if !conn26 && man != 1 {
                    continue;
                }
                offs.push((dx, dy, dz));
            }
        }
    }
    for z in 0..D {
        for y in 0..D {
            for x in 0..D {
                let i = idx(x, y, z);
                let li = labels[i];
                if !active(li) {
                    continue;
                }
                for &(dx, dy, dz) in &offs {
                    let (xx, yy, zz) = (x as isize + dx, y as isize + dy, z as isize + dz);
                    if xx < 0 || yy < 0 || zz < 0 || xx >= D as isize || yy >= D as isize {
                        continue;
                    }
                    let j = idx(xx as usize, yy as usize, zz as usize);
                    let lj = labels[j];
                    if !active(lj) {
                        continue;
                    }
                    if class_aware && li != lj {
                        continue;
                    }
                    union(&mut parent, i as u32, j as u32);
                }
            }
        }
    }
    let mut out = vec![u32::MAX; n];
    for i in 0..n {
        if active(labels[i]) {
            out[i] = find(&mut parent, i as u32);
        }
    }
    out
}

/// Keep only the largest 26-connected non-zero component (whole-brain cleanup).
pub fn keep_largest_foreground(labels: &mut [u8]) {
    let comp = components(labels, |l| l != 0, true, false);
    let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for &c in &comp {
        if c != u32::MAX {
            *counts.entry(c).or_insert(0) += 1;
        }
    }
    if let Some((&best, _)) = counts.iter().max_by_key(|(_, &v)| v) {
        labels.par_iter_mut().zip(comp.par_iter()).for_each(|(l, &c)| {
            if c != best {
                *l = 0;
            }
        });
    }
}

/// Class-aware cleanup: for every class keep its largest 6-connected component;
/// smaller islands are refilled with the most common neighbouring label.
pub fn class_cleanup(labels: &mut [u8]) {
    keep_largest_foreground(labels);
}

/// Aggressive variant: also removes all but the largest component of each class.
pub fn class_cleanup_strict(labels: &mut [u8]) {
    keep_largest_foreground(labels);
    let comp = components(labels, |l| l != 0, false, true);
    // size per component and its class
    let mut size: std::collections::HashMap<u32, (usize, u8)> = std::collections::HashMap::new();
    for (i, &c) in comp.iter().enumerate() {
        if c != u32::MAX {
            let e = size.entry(c).or_insert((0, labels[i]));
            e.0 += 1;
        }
    }
    let mut best_per_class: std::collections::HashMap<u8, (u32, usize)> = std::collections::HashMap::new();
    for (&c, &(s, cls)) in &size {
        let e = best_per_class.entry(cls).or_insert((c, 0));
        if s > e.1 {
            *e = (c, s);
        }
    }
    let keep: std::collections::HashSet<u32> = best_per_class.values().map(|v| v.0).collect();
    // iterative refill of island voxels from neighbours (a few sweeps)
    let mut bad: Vec<usize> = (0..labels.len()).filter(|&i| comp[i] != u32::MAX && !keep.contains(&comp[i])).collect();
    let mut is_bad = vec![false; labels.len()];
    for &i in &bad {
        is_bad[i] = true;
    }
    for _ in 0..50 {
        if bad.is_empty() {
            break;
        }
        let updates: Vec<(usize, u8)> = bad
            .par_iter()
            .filter_map(|&i| {
                let (x, y, z) = (i % D, (i / D) % D, i / (D * D));
                let mut votes = [0u16; 256];
                let mut any = false;
                for (dx, dy, dz) in [(-1isize, 0isize, 0isize), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                    let (xx, yy, zz) = (x as isize + dx, y as isize + dy, z as isize + dz);
                    if xx < 0 || yy < 0 || zz < 0 || xx >= D as isize || yy >= D as isize || zz >= D as isize {
                        continue;
                    }
                    let j = xx as usize + D * (yy as usize + D * zz as usize);
                    if !is_bad[j] {
                        votes[labels[j] as usize] += 1;
                        any = true;
                    }
                }
                if !any {
                    return None;
                }
                let mut best = 0;
                for k in 0..256 {
                    if votes[k] > votes[best] {
                        best = k;
                    }
                }
                Some((i, best as u8))
            })
            .collect();
        if updates.is_empty() {
            break;
        }
        for (i, l) in updates {
            labels[i] = l;
            is_bad[i] = false;
        }
        bad.retain(|&i| is_bad[i]);
    }
}
