use std::f32::consts::PI;

const GRID_EMPTY: u32 = u32::MAX;
const GRID_MAX_DIM: usize = 128;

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

/// Zero-per-iteration-allocation intrusive linked-list spatial grid.
/// Inserting nodes in `(0..n).rev()` ensures each bucket's linked list is in
/// strictly ascending node-index order, preserving deterministic traversal.
struct SpatialGrid {
    head: Vec<u32>,
    next: Vec<u32>,
    cell_x: Vec<u32>,
    cell_y: Vec<u32>,
    cols: usize,
    rows: usize,
}

impl SpatialGrid {
    fn with_capacity(n: usize) -> Self {
        Self {
            head: Vec::new(),
            next: vec![GRID_EMPTY; n],
            cell_x: vec![0; n],
            cell_y: vec![0; n],
            cols: 1,
            rows: 1,
        }
    }

    fn rebuild(&mut self, pos_x: &[f32], pos_y: &[f32], cell_size: f32) {
        let n = pos_x.len();
        if n == 0 {
            self.cols = 1;
            self.rows = 1;
            return;
        }
        if self.next.len() < n {
            self.next.resize(n, GRID_EMPTY);
            self.cell_x.resize(n, 0);
            self.cell_y.resize(n, 0);
        }

        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (&x, &y) in pos_x.iter().zip(pos_y.iter()) {
            if x.is_finite() {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
            if y.is_finite() {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
        if !min_x.is_finite() || !max_x.is_finite() {
            min_x = 0.0;
            max_x = 1.0;
        }
        if !min_y.is_finite() || !max_y.is_finite() {
            min_y = 0.0;
            max_y = 1.0;
        }

        let span_x = (max_x - min_x).max(0.0);
        let span_y = (max_y - min_y).max(0.0);
        let max_span = span_x.max(span_y);
        let eff_cell = cell_size
            .max(1e-4)
            .max(max_span / ((GRID_MAX_DIM - 1) as f32));
        let inv_cell = 1.0 / eff_cell;

        let cols = (((span_x * inv_cell).floor() as usize) + 1).clamp(1, GRID_MAX_DIM);
        let rows = (((span_y * inv_cell).floor() as usize) + 1).clamp(1, GRID_MAX_DIM);
        let total_cells = cols * rows;
        if self.head.len() < total_cells {
            self.head.resize(total_cells, GRID_EMPTY);
        }
        self.head[..total_cells].fill(GRID_EMPTY);
        self.cols = cols;
        self.rows = rows;

        let max_cx = (cols - 1) as i32;
        let max_cy = (rows - 1) as i32;

        // Insert in reverse order so bucket traversal visits indices in strictly ascending order.
        for i in (0..n).rev() {
            let cx = (((pos_x[i] - min_x) * inv_cell).floor() as i32).clamp(0, max_cx) as usize;
            let cy = (((pos_y[i] - min_y) * inv_cell).floor() as i32).clamp(0, max_cy) as usize;
            let cell = cy * cols + cx;
            self.cell_x[i] = cx as u32;
            self.cell_y[i] = cy as u32;
            self.next[i] = self.head[cell];
            self.head[cell] = i as u32;
        }
    }

    #[inline]
    fn for_each_neighbor_pair(&self, n: usize, mut f: impl FnMut(usize, usize)) {
        let max_x = (self.cols - 1) as isize;
        let max_y = (self.rows - 1) as isize;
        for i in 0..n {
            let cx = self.cell_x[i] as isize;
            let cy = self.cell_y[i] as isize;
            let x0 = (cx - 1).max(0) as usize;
            let x1 = (cx + 1).min(max_x) as usize;
            let y0 = (cy - 1).max(0) as usize;
            let y1 = (cy + 1).min(max_y) as usize;
            for nx in x0..=x1 {
                for ny in y0..=y1 {
                    let mut cur = self.head[ny * self.cols + nx];
                    while cur != GRID_EMPTY {
                        let j = cur as usize;
                        if j > i {
                            f(i, j);
                        }
                        cur = self.next[j];
                    }
                }
            }
        }
    }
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
    let mut grid = if n > 160 {
        SpatialGrid::with_capacity(n)
    } else {
        SpatialGrid::with_capacity(0)
    };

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
            grid.rebuild(&pos_x, &pos_y, cell_size);
            grid.for_each_neighbor_pair(n, |i, j| {
                apply_repulsion(i, j, &pos_x, &pos_y, nodes, k_sq, &mut disp_x, &mut disp_y);
            });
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
                    apply_relax_pair(
                        i,
                        j,
                        &mut pos_x,
                        &mut pos_y,
                        nodes,
                        base_sep,
                        strength,
                        graph_seed,
                    );
                }
            }
        } else {
            grid.rebuild(&pos_x, &pos_y, 0.18);
            grid.for_each_neighbor_pair(n, |i, j| {
                apply_relax_pair(
                    i,
                    j,
                    &mut pos_x,
                    &mut pos_y,
                    nodes,
                    base_sep,
                    strength,
                    graph_seed,
                );
            });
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
    let r_bound_sq = r_bound * r_bound;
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
    let cutoff = (k * 3.0).max(0.04);
    let cutoff_sq = cutoff * cutoff;
    let stop_eps = (r_bound * 0.002).max(0.00025);
    let stop_eps_sq = stop_eps * stop_eps;

    let mut disp_x = vec![0.0f32; n];
    let mut disp_y = vec![0.0f32; n];
    let mut grid = if n > 48 {
        SpatialGrid::with_capacity(n)
    } else {
        SpatialGrid::with_capacity(0)
    };

    for iter in 0..iters {
        disp_x.fill(0.0);
        disp_y.fill(0.0);

        if n <= 48 {
            for i in 0..n {
                for j in (i + 1)..n {
                    apply_pocket_repulsion(
                        i,
                        j,
                        &pos_x,
                        &pos_y,
                        k_sq,
                        cutoff_sq,
                        &mut disp_x,
                        &mut disp_y,
                    );
                }
            }
        } else {
            grid.rebuild(&pos_x, &pos_y, cutoff);
            grid.for_each_neighbor_pair(n, |i, j| {
                apply_pocket_repulsion(
                    i,
                    j,
                    &pos_x,
                    &pos_y,
                    k_sq,
                    cutoff_sq,
                    &mut disp_x,
                    &mut disp_y,
                );
            });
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
        let mut max_move_sq = 0.0f32;
        for i in 0..n {
            let old_x = pos_x[i];
            let old_y = pos_y[i];
            let d = (disp_x[i] * disp_x[i] + disp_y[i] * disp_y[i]).sqrt();
            if d > 1e-6 && d.is_finite() {
                let step = d.min(temp);
                pos_x[i] += (disp_x[i] / d) * step;
                pos_y[i] += (disp_y[i] / d) * step;
            }
            let rad_sq = pos_x[i] * pos_x[i] + pos_y[i] * pos_y[i];
            if rad_sq > r_bound_sq {
                let rad = rad_sq.sqrt();
                pos_x[i] = (pos_x[i] / rad) * r_bound;
                pos_y[i] = (pos_y[i] / rad) * r_bound;
            }
            let mx = pos_x[i] - old_x;
            let my = pos_y[i] - old_y;
            let move_sq = mx * mx + my * my;
            if move_sq > max_move_sq {
                max_move_sq = move_sq;
            }
        }

        if iter > 10 && max_move_sq < stop_eps_sq {
            break;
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
#[inline]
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_pocket_repulsion(
    i: usize,
    j: usize,
    pos_x: &[f32],
    pos_y: &[f32],
    k_sq: f32,
    cutoff_sq: f32,
    disp_x: &mut [f32],
    disp_y: &mut [f32],
) {
    let dx = pos_x[i] - pos_x[j];
    let dy = pos_y[i] - pos_y[j];
    let raw_dist_sq = dx * dx + dy * dy;
    if raw_dist_sq > cutoff_sq {
        return;
    }
    let dist = (raw_dist_sq + 0.0001).sqrt();
    let force = (k_sq / dist).min(0.4);
    let fx = (dx / dist) * force;
    let fy = (dy / dist) * force;
    disp_x[i] += fx;
    disp_y[i] += fy;
    disp_x[j] -= fx;
    disp_y[j] -= fy;
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_relax_pair(
    i: usize,
    j: usize,
    pos_x: &mut [f32],
    pos_y: &mut [f32],
    nodes: &[LayoutNodeInput],
    base_sep: f32,
    strength: f32,
    graph_seed: u64,
) {
    let min_sep = (base_sep + (nodes[i].radius + nodes[j].radius) * 0.85).min(0.18);
    let mut dx = pos_x[i] - pos_x[j];
    let mut dy = pos_y[i] - pos_y[j];
    let dist_sq = dx * dx + dy * dy;
    if dist_sq < min_sep * min_sep {
        if dist_sq < 1e-8 {
            let (jx, jy) =
                deterministic_jitter(graph_seed ^ nodes[i].stable_id ^ nodes[j].stable_id);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_nodes(n: usize) -> Vec<LayoutNodeInput> {
        (0..n)
            .map(|i| LayoutNodeInput {
                stable_id: (i as u64).wrapping_add(1),
                radius: 0.02,
            })
            .collect()
    }

    fn sample_chain_edges(n: usize) -> Vec<LayoutEdgeInput> {
        (0..n.saturating_sub(1))
            .map(|i| LayoutEdgeInput {
                src: i,
                dst: i + 1,
                weight: 1.5,
            })
            .collect()
    }

    #[test]
    fn spatial_grid_visits_strictly_ascending_pairs_once() {
        let pos_x = [0.1, 0.12, 0.14, 0.5, 0.51];
        let pos_y = [0.1, 0.11, 0.13, 0.5, 0.52];
        let mut grid = SpatialGrid::with_capacity(pos_x.len());
        grid.rebuild(&pos_x, &pos_y, 0.1);
        let mut pairs = Vec::new();
        grid.for_each_neighbor_pair(pos_x.len(), |i, j| pairs.push((i, j)));
        assert_eq!(pairs, vec![(0, 1), (0, 2), (1, 2), (3, 4)]);
    }

    #[test]
    fn community_layout_large_is_deterministic_and_bounded() {
        let nodes = sample_nodes(280);
        let edges = sample_chain_edges(280);
        let a = compute_community_layout(&nodes, &edges, 0xCAFE_BABE);
        let b = compute_community_layout(&nodes, &edges, 0xCAFE_BABE);
        assert_eq!(a, b);
        assert_eq!(a.len(), 280);
        for &(x, y) in &a {
            assert!(x.is_finite() && (0.06..=0.94).contains(&x));
            assert!(y.is_finite() && (0.06..=0.94).contains(&y));
        }
        // Verify n > 220 relax pass actually separates overlapping nodes instead of dead-guarding.
        let mut min_dist = f32::INFINITY;
        for i in 0..a.len() {
            for j in (i + 1)..a.len() {
                let d = (a[i].0 - a[j].0).hypot(a[i].1 - a[j].1);
                if d < min_dist {
                    min_dist = d;
                }
            }
        }
        assert!(min_dist > 0.005, "expected separated hubs, got min_dist={min_dist}");
    }

    #[test]
    fn pocket_layout_small_and_large_are_deterministic_and_bounded() {
        for n in [12usize, 160] {
            let nodes = sample_nodes(n);
            let edges = sample_chain_edges(n);
            let a = compute_local_pocket_layout(&nodes, &edges, 0.5, 0.5, 0.18, 0x1234_5678);
            let b = compute_local_pocket_layout(&nodes, &edges, 0.5, 0.5, 0.18, 0x1234_5678);
            assert_eq!(a, b);
            assert_eq!(a.len(), n);
            for &(x, y) in &a {
                assert!(x.is_finite() && (0.03..=0.97).contains(&x));
                assert!(y.is_finite() && (0.03..=0.97).contains(&y));
            }
        }
    }
}
