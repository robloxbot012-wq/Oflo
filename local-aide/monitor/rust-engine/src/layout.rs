use std::f32::consts::PI;

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn deterministic_jitter(seed: u64) -> (f32, f32) {
    let h1 = fnv1a_64(&seed.to_le_bytes());
    let h2 = fnv1a_64(&h1.to_le_bytes());
    let a = ((h1 & 0xFFFF) as f32 / 65535.0) - 0.5;
    let b = ((h2 & 0xFFFF) as f32 / 65535.0) - 0.5;
    (a, b)
}

#[derive(Debug, Clone)]
pub struct LayoutNodeInput {
    pub stable_id: u64,
    pub radius: f32,
}

#[derive(Debug, Clone)]
pub struct LayoutEdgeInput {
    pub src: usize,
    pub dst: usize,
    pub weight: f32,
}

/// Deterministic golden-angle + grid-hashed Fruchterman-Reingold layout normalized to [0.06, 0.94].
pub fn compute_community_layout(
    nodes: &[LayoutNodeInput],
    edges: &[LayoutEdgeInput],
    graph_seed: u64,
) -> Vec<(f32, f32)> {
    let n = nodes.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(0.5, 0.5)];
    }

    let mut pos_x = vec![0.0f32; n];
    let mut pos_y = vec![0.0f32; n];
    let golden_angle = PI * (3.0 - 5.0f32.sqrt());

    for (i, node) in nodes.iter().enumerate() {
        let r = ((i as f32 + 0.5) / (n as f32)).sqrt() * 0.42;
        let theta = (i as f32) * golden_angle;
        let (jx, jy) = deterministic_jitter(graph_seed ^ node.stable_id);
        pos_x[i] = 0.5 + r * theta.cos() + jx * 0.006;
        pos_y[i] = 0.5 + r * theta.sin() + jy * 0.006;
    }

    let k = (0.85 / (n as f32).sqrt()).clamp(0.035, 0.28);
    let k_sq = k * k;
    let max_iters = if n <= 200 { 110 } else { 75 };
    let mut disp_x = vec![0.0f32; n];
    let mut disp_y = vec![0.0f32; n];

    let cell_size = (k * 2.4).max(0.08);
    let mut grid: rustc_hash::FxHashMap<(i32, i32), Vec<usize>> = rustc_hash::FxHashMap::default();

    for iter in 0..max_iters {
        disp_x.fill(0.0);
        disp_y.fill(0.0);

        if n <= 160 {
            for i in 0..n {
                for j in (i + 1)..n {
                    apply_repulsion(i, j, &pos_x, &pos_y, nodes, k_sq, &mut disp_x, &mut disp_y);
                }
            }
        } else {
            grid.clear();
            for i in 0..n {
                let cx = (pos_x[i] / cell_size).floor() as i32;
                let cy = (pos_y[i] / cell_size).floor() as i32;
                grid.entry((cx, cy)).or_default().push(i);
            }
            for i in 0..n {
                let cx = (pos_x[i] / cell_size).floor() as i32;
                let cy = (pos_y[i] / cell_size).floor() as i32;
                for ox in -1..=1 {
                    for oy in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + ox, cy + oy)) {
                            for &j in bucket {
                                if j > i {
                                    apply_repulsion(
                                        i,
                                        j,
                                        &pos_x,
                                        &pos_y,
                                        nodes,
                                        k_sq,
                                        &mut disp_x,
                                        &mut disp_y,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        for edge in edges {
            if edge.src >= n || edge.dst >= n || edge.src == edge.dst {
                continue;
            }
            let dx = pos_x[edge.src] - pos_x[edge.dst];
            let dy = pos_y[edge.src] - pos_y[edge.dst];
            let dist = (dx * dx + dy * dy).sqrt().max(0.001);
            let w_scale = (1.0 + edge.weight.max(0.0)).ln().clamp(0.4, 2.0);
            let force = (dist * dist / k) * 0.22 * w_scale;
            let fx = (dx / dist) * force;
            let fy = (dy / dist) * force;
            disp_x[edge.src] -= fx;
            disp_y[edge.src] -= fy;
            disp_x[edge.dst] += fx;
            disp_y[edge.dst] += fy;
        }

        // Gentle gravity keeps disconnected components centered instead of flying off-screen.
        for i in 0..n {
            disp_x[i] += (0.5 - pos_x[i]) * 0.08;
            disp_y[i] += (0.5 - pos_y[i]) * 0.08;
        }

        let temp = 0.14 * (1.0 - (iter as f32) / (max_iters as f32)).max(0.02);
        let mut max_step = 0.0f32;
        for i in 0..n {
            let d = (disp_x[i] * disp_x[i] + disp_y[i] * disp_y[i]).sqrt();
            if d > 1e-6 && d.is_finite() {
                let step = d.min(temp);
                pos_x[i] += (disp_x[i] / d) * step;
                pos_y[i] += (disp_y[i] / d) * step;
                if step > max_step {
                    max_step = step;
                }
            }
        }

        if iter > 20 && max_step < 0.00045 {
            break;
        }
    }

    normalize_positions(&mut pos_x, &mut pos_y, 0.06, 0.94);

    // Deterministic minimum-separation relaxation so connected core hubs never
    // collapse into a tight overlapping center knot.
    let relax_passes = if n <= 220 { 22 } else { 8 };
    let base_sep = (0.72 / (n as f32).sqrt()).clamp(0.032, 0.14);
    for pass in 0..relax_passes {
        let strength = 0.42 * (1.0 - (pass as f32) / (relax_passes as f32 + 4.0));
        if n <= 220 {
            for i in 0..n {
                for j in (i + 1)..n {
                    let min_sep = (base_sep + (nodes[i].radius + nodes[j].radius) * 0.85).min(0.18);
                    let mut dx = pos_x[i] - pos_x[j];
                    let mut dy = pos_y[i] - pos_y[j];
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq < min_sep * min_sep {
                        if dist_sq < 1e-8 {
                            let (jx, jy) = deterministic_jitter(graph_seed ^ nodes[i].stable_id ^ nodes[j].stable_id);
                            dx = if jx.abs() < 0.01 { 0.01 } else { jx };
                            dy = jy;
                        }
                        let dist = (dx * dx + dy * dy).sqrt().max(1e-5);
                        let push = (min_sep - dist) * 0.5 * strength;
                        let px = (dx / dist) * push;
                        let py = (dy / dist) * push;
                        pos_x[i] += px;
                        pos_y[i] += py;
                        pos_x[j] -= px;
                        pos_y[j] -= py;
                    }
                }
            }
        }
    }

    normalize_positions(&mut pos_x, &mut pos_y, 0.06, 0.94);
    pos_x.into_iter().zip(pos_y).collect()
}

/// Deterministic local-pocket Fruchterman-Reingold layout for symbols inside an expanded community.
pub fn compute_local_pocket_layout(
    nodes: &[LayoutNodeInput],
    edges: &[LayoutEdgeInput],
    center_x: f32,
    center_y: f32,
    pocket_radius: f32,
    seed: u64,
) -> Vec<(f32, f32)> {
    let n = nodes.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(center_x.clamp(0.03, 0.97), center_y.clamp(0.03, 0.97))];
    }

    let r_bound = pocket_radius.clamp(0.10, 0.34);
    let mut pos_x = vec![0.0f32; n];
    let mut pos_y = vec![0.0f32; n];
    let golden_angle = PI * (3.0 - 5.0f32.sqrt());

    for (i, node) in nodes.iter().enumerate() {
        let r = ((i as f32 + 0.5) / (n as f32)).sqrt() * r_bound * 0.85;
        let theta = (i as f32) * golden_angle;
        let (jx, jy) = deterministic_jitter(seed ^ node.stable_id);
        pos_x[i] = r * theta.cos() + jx * 0.004;
        pos_y[i] = r * theta.sin() + jy * 0.004;
    }

    let k = (r_bound * 1.45 / (n as f32).sqrt()).clamp(0.015, 0.12);
    let k_sq = k * k;
    let iters = if n <= 80 { 55 } else { 35 };
    let mut disp_x = vec![0.0f32; n];
    let mut disp_y = vec![0.0f32; n];

    for iter in 0..iters {
        disp_x.fill(0.0);
        disp_y.fill(0.0);

        for i in 0..n {
            for j in (i + 1)..n {
                let dx = pos_x[i] - pos_x[j];
                let dy = pos_y[i] - pos_y[j];
                let dist_sq = dx * dx + dy * dy + 0.0001;
                let dist = dist_sq.sqrt();
                let force = (k_sq / dist).min(0.4);
                let fx = (dx / dist) * force;
                let fy = (dy / dist) * force;
                disp_x[i] += fx;
                disp_y[i] += fy;
                disp_x[j] -= fx;
                disp_y[j] -= fy;
            }
        }

        for edge in edges {
            if edge.src >= n || edge.dst >= n || edge.src == edge.dst {
                continue;
            }
            let dx = pos_x[edge.src] - pos_x[edge.dst];
            let dy = pos_y[edge.src] - pos_y[edge.dst];
            let dist = (dx * dx + dy * dy).sqrt().max(0.001);
            let force = (dist * dist / k) * 0.45;
            let fx = (dx / dist) * force;
            let fy = (dy / dist) * force;
            disp_x[edge.src] -= fx;
            disp_y[edge.src] -= fy;
            disp_x[edge.dst] += fx;
            disp_y[edge.dst] += fy;
        }

        let temp = r_bound * 0.22 * (1.0 - (iter as f32) / (iters as f32)).max(0.04);
        for i in 0..n {
            let d = (disp_x[i] * disp_x[i] + disp_y[i] * disp_y[i]).sqrt();
            if d > 1e-6 && d.is_finite() {
                let step = d.min(temp);
                pos_x[i] += (disp_x[i] / d) * step;
                pos_y[i] += (disp_y[i] / d) * step;
            }
            let rad = (pos_x[i] * pos_x[i] + pos_y[i] * pos_y[i]).sqrt();
            if rad > r_bound {
                pos_x[i] = (pos_x[i] / rad) * r_bound;
                pos_y[i] = (pos_y[i] / rad) * r_bound;
            }
        }
    }

    pos_x
        .into_iter()
        .zip(pos_y)
        .map(|(lx, ly)| {
            let wx = (center_x + lx).clamp(0.03, 0.97);
            let wy = (center_y + ly).clamp(0.03, 0.97);
            (
                if wx.is_finite() { wx } else { 0.5 },
                if wy.is_finite() { wy } else { 0.5 },
            )
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn apply_repulsion(
    i: usize,
    j: usize,
    pos_x: &[f32],
    pos_y: &[f32],
    nodes: &[LayoutNodeInput],
    k_sq: f32,
    disp_x: &mut [f32],
    disp_y: &mut [f32],
) {
    let dx = pos_x[i] - pos_x[j];
    let dy = pos_y[i] - pos_y[j];
    let dist_sq = dx * dx + dy * dy + 0.00015;
    let dist = dist_sq.sqrt();
    let min_sep = (nodes[i].radius + nodes[j].radius) * 1.15;
    let mut force = k_sq / dist;
    if dist < min_sep {
        force += (min_sep - dist) * 2.5;
    }
    let force = force.min(1.5);
    let fx = (dx / dist) * force;
    let fy = (dy / dist) * force;
    disp_x[i] += fx;
    disp_y[i] += fy;
    disp_x[j] -= fx;
    disp_y[j] -= fy;
}

fn normalize_positions(xs: &mut [f32], ys: &mut [f32], lo: f32, hi: f32) {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if x.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
        }
        if y.is_finite() {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }

    let span_x = (max_x - min_x).max(1e-5);
    let span_y = (max_y - min_y).max(1e-5);
    let range = hi - lo;

    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        *x = if x.is_finite() {
            (lo + ((*x - min_x) / span_x) * range).clamp(lo, hi)
        } else {
            0.5
        };
        *y = if y.is_finite() {
            (lo + ((*y - min_y) / span_y) * range).clamp(lo, hi)
        } else {
            0.5
        };
    }
}
