use crate::layout::{
    compute_community_layout, compute_local_pocket_layout, fnv1a_64, LayoutEdgeInput,
    LayoutNodeInput,
};
use crate::models::{
    CommunityEdgeDto, CommunityNodeDto, GraphProjectionDto, GraphProjectionRequest, GraphStatsDto,
    RawAutoState, RawGraphFile, SymbolEdgeDto, SymbolNodeDto, TouchedFileInput,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

#[derive(Debug, Clone)]
struct CachedSymbol {
    id: String,
    label: String,
    label_lower: String,
    community_id: i32,
    source_file: String,
    norm_source_file: String,
    source_location: String,
    file_type: String,
    callable: bool,
    degree: u32,
}

#[derive(Debug, Clone)]
struct CachedLink {
    src_idx: usize,
    dst_idx: usize,
    relation: String,
    weight: f32,
}

#[derive(Debug, Clone)]
struct CachedCommunity {
    id: i32,
    name: String,
    name_lower: String,
    member_indices: Vec<usize>,
    file_count: usize,
    top_files: Vec<String>,
    x: f32,
    y: f32,
    radius: f32,
}

#[derive(Debug, Clone)]
struct CachedCommunityEdge {
    src_comm_id: i32,
    dst_comm_id: i32,
    weight: u32,
}

#[derive(Debug)]
struct CachedGraph {
    graph_mtime_ns: u128,
    graph_size: u64,
    auto_mtime_ns: u128,
    repo_name: String,
    revision: u64,
    structural_hash: String,
    updated_at_unix: f64,
    code_files: usize,
    delta_summary: String,
    graph_html_exists: bool,
    graph_html_path: String,
    symbols: Vec<CachedSymbol>,
    links: Vec<CachedLink>,
    communities: Vec<CachedCommunity>,
    community_edges: Vec<CachedCommunityEdge>,
    comm_id_to_idx: FxHashMap<i32, usize>,
    seed: u64,
}

pub struct GraphEngine {
    repo_root: PathBuf,
    norm_repo_root: String,
    cached: Option<CachedGraph>,
}

impl GraphEngine {
    pub fn new(repo_root: &str) -> Self {
        let trimmed = repo_root.trim().trim_end_matches(['\\', '/']);
        let norm = normalize_rel_path(trimmed);
        Self {
            repo_root: PathBuf::from(trimmed),
            norm_repo_root: norm,
            cached: None,
        }
    }

    pub fn sync_and_project(&mut self, req: &GraphProjectionRequest) -> GraphProjectionDto {
        let start = Instant::now();
        let out_dir = self.repo_root.join("graphify-out");
        let graph_path = out_dir.join("graph.json");
        let auto_path = out_dir.join("auto_state.json");
        let delta_path = out_dir.join(".auto_latest_delta.md");
        let html_path = out_dir.join("graph.html");

        let graph_meta = match std::fs::metadata(&graph_path) {
            Ok(m) => m,
            Err(_) => {
                self.cached = None;
                return self.empty_projection("missing", None, start);
            }
        };

        let graph_mtime_ns = file_mtime_ns(&graph_meta);
        let graph_size = graph_meta.len();
        let auto_mtime_ns = std::fs::metadata(&auto_path)
            .map(|m| file_mtime_ns(&m))
            .unwrap_or(0);

        let needs_reload = req.force_reload
            || match &self.cached {
                None => true,
                Some(c) => {
                    c.graph_mtime_ns != graph_mtime_ns
                        || c.graph_size != graph_size
                        || c.auto_mtime_ns != auto_mtime_ns
                }
            };

        if needs_reload {
            match self.load_graph(
                &graph_path,
                &auto_path,
                &delta_path,
                &html_path,
                graph_mtime_ns,
                graph_size,
                auto_mtime_ns,
            ) {
                Ok(loaded) => self.cached = Some(loaded),
                Err(err) => {
                    self.cached = None;
                    return self.empty_projection("error", Some(err), start);
                }
            }
        }

        let Some(graph) = &self.cached else {
            return self.empty_projection("missing", None, start);
        };

        self.project_cached(graph, req, start)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_graph(
        &self,
        graph_path: &Path,
        auto_path: &Path,
        delta_path: &Path,
        html_path: &Path,
        graph_mtime_ns: u128,
        graph_size: u64,
        auto_mtime_ns: u128,
    ) -> Result<CachedGraph, String> {
        let raw_bytes =
            std::fs::read(graph_path).map_err(|e| format!("Failed to read graph.json: {e}"))?;
        let raw_graph: RawGraphFile = serde_json::from_slice(&raw_bytes)
            .map_err(|e| format!("Invalid graph.json schema: {e}"))?;

        let auto_state: RawAutoState = std::fs::read(auto_path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();

        let delta_summary = std::fs::read_to_string(delta_path)
            .ok()
            .map(|s| compact_delta(&s))
            .unwrap_or_default();

        let repo_name = if !auto_state.repo_name.is_empty() {
            auto_state.repo_name.clone()
        } else {
            self.repo_root
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "repo".to_string())
        };

        let mut id_to_idx: FxHashMap<String, usize> =
            FxHashMap::with_capacity_and_hasher(raw_graph.nodes.len(), Default::default());
        let mut symbols: Vec<CachedSymbol> = Vec::with_capacity(raw_graph.nodes.len());
        let mut comm_names: FxHashMap<i32, String> = FxHashMap::default();

        for n in raw_graph.nodes {
            if id_to_idx.contains_key(&n.id) {
                continue;
            }
            let idx = symbols.len();
            let cid = n.community.unwrap_or(-1);
            if !n.community_name.trim().is_empty() {
                comm_names
                    .entry(cid)
                    .or_insert_with(|| n.community_name.trim().to_string());
            }
            let label = if n.label.is_empty() {
                n.id.clone()
            } else {
                n.label
            };
            let label_lower = label.to_ascii_lowercase();
            let norm_source_file = normalize_rel_path(&n.source_file);
            id_to_idx.insert(n.id.clone(), idx);
            symbols.push(CachedSymbol {
                id: n.id,
                label,
                label_lower,
                community_id: cid,
                source_file: n.source_file,
                norm_source_file,
                source_location: n.source_location,
                file_type: n.file_type,
                callable: n.callable,
                degree: 0,
            });
        }

        let mut links: Vec<CachedLink> = Vec::with_capacity(raw_graph.links.len());
        for l in raw_graph.links {
            let (Some(&si), Some(&di)) = (id_to_idx.get(&l.source), id_to_idx.get(&l.target))
            else {
                continue;
            };
            if si == di {
                continue;
            }
            symbols[si].degree = symbols[si].degree.saturating_add(1);
            symbols[di].degree = symbols[di].degree.saturating_add(1);
            links.push(CachedLink {
                src_idx: si,
                dst_idx: di,
                relation: l.relation,
                weight: if l.weight.is_finite() && l.weight > 0.0 {
                    l.weight
                } else {
                    1.0
                },
            });
        }

        // Group symbols into deterministic community map sorted by community_id.
        let mut comm_members: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (idx, sym) in symbols.iter().enumerate() {
            comm_members.entry(sym.community_id).or_default().push(idx);
        }

        let mut communities: Vec<CachedCommunity> = Vec::with_capacity(comm_members.len());
        let mut comm_id_to_idx: FxHashMap<i32, usize> =
            FxHashMap::with_capacity_and_hasher(comm_members.len(), Default::default());

        let mut layout_inputs: Vec<LayoutNodeInput> = Vec::with_capacity(comm_members.len());
        let seed_source = if !auto_state.structural_hash.is_empty() {
            auto_state.structural_hash.as_bytes()
        } else {
            repo_name.as_bytes()
        };
        let seed = fnv1a_64(seed_source);

        for (cid, members) in comm_members {
            let mut file_counts: FxHashMap<&str, usize> = FxHashMap::default();
            let mut best_sym_idx = members[0];
            for &mi in &members {
                let s = &symbols[mi];
                if !s.source_file.is_empty() {
                    *file_counts.entry(s.source_file.as_str()).or_insert(0) += 1;
                }
                if s.degree > symbols[best_sym_idx].degree {
                    best_sym_idx = mi;
                }
            }
            let mut ranked_files: Vec<(&str, usize)> = file_counts.into_iter().collect();
            ranked_files.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let file_count = ranked_files.len();
            let top_files: Vec<String> = ranked_files
                .iter()
                .take(5)
                .map(|(f, _)| (*f).to_string())
                .collect();

            let name = comm_names
                .get(&cid)
                .cloned()
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    top_files.first().and_then(|first_file| {
                        Path::new(first_file)
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .filter(|s| !s.is_empty())
                    })
                })
                .unwrap_or_else(|| symbols[best_sym_idx].label.clone());

            let radius = (((members.len() as f32).sqrt() * 0.0085) + 0.012).clamp(0.014, 0.048);
            let idx = communities.len();
            comm_id_to_idx.insert(cid, idx);
            layout_inputs.push(LayoutNodeInput {
                stable_id: (cid as i64 as u64).wrapping_add(1),
                radius,
            });
            communities.push(CachedCommunity {
                id: cid,
                name_lower: name.to_ascii_lowercase(),
                name,
                member_indices: members,
                file_count,
                top_files,
                x: 0.5,
                y: 0.5,
                radius,
            });
        }

        // Aggregate inter-community edges
        let mut inter_edges: BTreeMap<(i32, i32), u32> = BTreeMap::new();
        for l in &links {
            let ca = symbols[l.src_idx].community_id;
            let cb = symbols[l.dst_idx].community_id;
            if ca == cb {
                continue;
            }
            let key = if ca < cb { (ca, cb) } else { (cb, ca) };
            *inter_edges.entry(key).or_insert(0) += 1;
        }

        let mut layout_edges: Vec<LayoutEdgeInput> = Vec::with_capacity(inter_edges.len());
        let mut community_edges: Vec<CachedCommunityEdge> = Vec::with_capacity(inter_edges.len());
        for ((ca, cb), weight) in inter_edges {
            if let (Some(&ia), Some(&ib)) = (comm_id_to_idx.get(&ca), comm_id_to_idx.get(&cb)) {
                layout_edges.push(LayoutEdgeInput {
                    src: ia,
                    dst: ib,
                    weight: weight as f32,
                });
                community_edges.push(CachedCommunityEdge {
                    src_comm_id: ca,
                    dst_comm_id: cb,
                    weight,
                });
            }
        }

        let positions = compute_community_layout(&layout_inputs, &layout_edges, seed);
        for (c, (x, y)) in communities.iter_mut().zip(positions) {
            c.x = x;
            c.y = y;
        }

        let code_files = if auto_state.stats.code_files > 0 {
            auto_state.stats.code_files
        } else {
            let uniq: FxHashSet<&str> = symbols
                .iter()
                .filter(|s| !s.source_file.is_empty())
                .map(|s| s.source_file.as_str())
                .collect();
            uniq.len()
        };

        Ok(CachedGraph {
            graph_mtime_ns,
            graph_size,
            auto_mtime_ns,
            repo_name,
            revision: auto_state.revision,
            structural_hash: auto_state.structural_hash,
            updated_at_unix: auto_state.updated_at,
            code_files,
            delta_summary,
            graph_html_exists: html_path.is_file(),
            graph_html_path: html_path.to_string_lossy().to_string(),
            symbols,
            links,
            communities,
            community_edges,
            comm_id_to_idx,
            seed,
        })
    }

    fn project_cached(
        &self,
        graph: &CachedGraph,
        req: &GraphProjectionRequest,
        start: Instant,
    ) -> GraphProjectionDto {
        let query_lower = req.search_query.trim().to_ascii_lowercase();
        let has_query = !query_lower.is_empty();
        let expanded_set: FxHashSet<i32> = req.expanded_communities.iter().copied().collect();
        let max_sym = req.max_symbols_per_community.clamp(16, 400);

        let touched_map = build_touched_map(&req.touched_files, &self.norm_repo_root);

        let mut sym_touch_kind: Vec<&'static str> = vec![""; graph.symbols.len()];
        let mut sym_search_hit: Vec<bool> = vec![false; graph.symbols.len()];
        let mut total_touched_nodes = 0usize;
        let mut total_matched_nodes = 0usize;

        for (idx, sym) in graph.symbols.iter().enumerate() {
            if !touched_map.is_empty() && !sym.norm_source_file.is_empty() {
                if let Some(&kind) = match_touched_file(&sym.norm_source_file, &touched_map) {
                    sym_touch_kind[idx] = kind;
                    total_touched_nodes += 1;
                }
            }
            if has_query
                && (sym.label_lower.contains(&query_lower)
                    || sym.norm_source_file.contains(&query_lower))
            {
                sym_search_hit[idx] = true;
                total_matched_nodes += 1;
            }
        }

        let mut touched_comms: FxHashSet<i32> = FxHashSet::default();
        let mut visible_comm_ids: FxHashSet<i32> = FxHashSet::default();
        let mut communities_out: Vec<CommunityNodeDto> = Vec::with_capacity(graph.communities.len());

        for comm in &graph.communities {
            let mut touched_count = 0usize;
            let mut best_kind: &'static str = "";
            let mut comm_matched = has_query && comm.name_lower.contains(&query_lower);

            for &mi in &comm.member_indices {
                let tk = sym_touch_kind[mi];
                if !tk.is_empty() {
                    touched_count += 1;
                    best_kind = merge_touch_kind(best_kind, tk);
                }
                if sym_search_hit[mi] {
                    comm_matched = true;
                }
            }

            let touched = touched_count > 0;
            if touched {
                touched_comms.insert(comm.id);
            }
            if req.touched_only && !touched {
                continue;
            }

            visible_comm_ids.insert(comm.id);
            communities_out.push(CommunityNodeDto {
                id: comm.id,
                name: comm.name.clone(),
                node_count: comm.member_indices.len(),
                file_count: comm.file_count,
                x: comm.x,
                y: comm.y,
                radius: comm.radius,
                expanded: expanded_set.contains(&comm.id),
                touched_by_chat: touched,
                touch_kind: best_kind.to_string(),
                touched_count,
                search_matched: comm_matched,
                top_files: comm.top_files.clone(),
            });
        }

        // For giant monorepos (e.g. 1,700+ communities), keep every touched, expanded, or
        // search-matched community plus the largest core communities up to 140 boxes so
        // the L0 canvas stays razor-sharp and readable while search still queries all symbols.
        const MAX_L0_COMMUNITIES: usize = 140;
        if !req.touched_only && communities_out.len() > MAX_L0_COMMUNITIES {
            communities_out.sort_by(|a, b| {
                b.expanded
                    .cmp(&a.expanded)
                    .then_with(|| b.touched_by_chat.cmp(&a.touched_by_chat))
                    .then_with(|| b.search_matched.cmp(&a.search_matched))
                    .then_with(|| b.node_count.cmp(&a.node_count))
                    .then_with(|| a.id.cmp(&b.id))
            });
            communities_out.truncate(MAX_L0_COMMUNITIES);
            visible_comm_ids = communities_out.iter().map(|c| c.id).collect();
        }

        let community_edges_out: Vec<CommunityEdgeDto> = graph
            .community_edges
            .iter()
            .filter(|e| {
                visible_comm_ids.contains(&e.src_comm_id)
                    && visible_comm_ids.contains(&e.dst_comm_id)
            })
            .map(|e| CommunityEdgeDto {
                source_id: e.src_comm_id,
                target_id: e.dst_comm_id,
                weight: e.weight,
                touched: touched_comms.contains(&e.src_comm_id)
                    || touched_comms.contains(&e.dst_comm_id),
            })
            .collect();

        // L1 expanded communities
        let mut expanded_nodes: Vec<SymbolNodeDto> = Vec::new();
        let mut included_sym_indices: FxHashSet<usize> = FxHashSet::default();

        for &cid in &req.expanded_communities {
            let Some(&cidx) = graph.comm_id_to_idx.get(&cid) else {
                continue;
            };
            let comm = &graph.communities[cidx];
            let mut ranked: Vec<usize> = comm
                .member_indices
                .iter()
                .copied()
                .filter(|&mi| !req.touched_only || !sym_touch_kind[mi].is_empty())
                .collect();

            ranked.sort_by(|&a, &b| {
                let ta = !sym_touch_kind[a].is_empty();
                let tb = !sym_touch_kind[b].is_empty();
                tb.cmp(&ta)
                    .then_with(|| sym_search_hit[b].cmp(&sym_search_hit[a]))
                    .then_with(|| graph.symbols[b].degree.cmp(&graph.symbols[a].degree))
                    .then_with(|| graph.symbols[a].id.cmp(&graph.symbols[b].id))
            });
            ranked.truncate(max_sym);

            let mut local_idx_map: FxHashMap<usize, usize> =
                FxHashMap::with_capacity_and_hasher(ranked.len(), Default::default());
            let mut local_nodes: Vec<LayoutNodeInput> = Vec::with_capacity(ranked.len());
            for (li, &sym_idx) in ranked.iter().enumerate() {
                local_idx_map.insert(sym_idx, li);
                included_sym_indices.insert(sym_idx);
                local_nodes.push(LayoutNodeInput {
                    stable_id: fnv1a_64(graph.symbols[sym_idx].id.as_bytes()),
                    radius: 0.01,
                });
            }

            let mut local_edges: Vec<LayoutEdgeInput> = Vec::new();
            for link in &graph.links {
                if let (Some(&la), Some(&lb)) = (
                    local_idx_map.get(&link.src_idx),
                    local_idx_map.get(&link.dst_idx),
                ) {
                    local_edges.push(LayoutEdgeInput {
                        src: la,
                        dst: lb,
                        weight: link.weight,
                    });
                }
            }

            let pocket_r = (comm.radius * 2.4).max(0.14);
            let coords = compute_local_pocket_layout(
                &local_nodes,
                &local_edges,
                comm.x,
                comm.y,
                pocket_r,
                graph.seed ^ (cid as i64 as u64),
            );

            for (&sym_idx, (x, y)) in ranked.iter().zip(coords) {
                let sym = &graph.symbols[sym_idx];
                let tk = sym_touch_kind[sym_idx];
                expanded_nodes.push(SymbolNodeDto {
                    id: sym.id.clone(),
                    label: sym.label.clone(),
                    community_id: sym.community_id,
                    source_file: sym.source_file.clone(),
                    source_location: sym.source_location.clone(),
                    file_type: sym.file_type.clone(),
                    callable: sym.callable,
                    x,
                    y,
                    degree: sym.degree,
                    touched_by_chat: !tk.is_empty(),
                    touch_kind: tk.to_string(),
                    search_matched: sym_search_hit[sym_idx],
                });
            }
        }

        let mut expanded_edges: Vec<SymbolEdgeDto> = Vec::new();
        if !included_sym_indices.is_empty() {
            for link in &graph.links {
                if included_sym_indices.contains(&link.src_idx)
                    && included_sym_indices.contains(&link.dst_idx)
                {
                    let touched = !sym_touch_kind[link.src_idx].is_empty()
                        || !sym_touch_kind[link.dst_idx].is_empty();
                    expanded_edges.push(SymbolEdgeDto {
                        source_id: graph.symbols[link.src_idx].id.clone(),
                        target_id: graph.symbols[link.dst_idx].id.clone(),
                        relation: link.relation.clone(),
                        weight: link.weight,
                        touched,
                    });
                }
            }
        }

        GraphProjectionDto {
            ok: true,
            status: "ready".to_string(),
            error: None,
            repo_root: self.repo_root.to_string_lossy().to_string(),
            repo_name: graph.repo_name.clone(),
            revision: graph.revision,
            structural_hash: graph.structural_hash.clone(),
            updated_at_unix: graph.updated_at_unix,
            delta_summary: graph.delta_summary.clone(),
            graph_html_exists: graph.graph_html_exists,
            graph_html_path: graph.graph_html_path.clone(),
            stats: GraphStatsDto {
                total_nodes: graph.symbols.len(),
                total_edges: graph.links.len(),
                total_communities: graph.communities.len(),
                code_files: graph.code_files,
                visible_communities: communities_out.len(),
                visible_symbols: expanded_nodes.len(),
            },
            communities: communities_out,
            community_edges: community_edges_out,
            expanded_nodes,
            expanded_edges,
            matched_count: total_matched_nodes,
            touched_node_count: total_touched_nodes,
            compute_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn empty_projection(
        &self,
        status: &str,
        error: Option<String>,
        start: Instant,
    ) -> GraphProjectionDto {
        let html_path = self.repo_root.join("graphify-out").join("graph.html");
        GraphProjectionDto {
            ok: status != "error",
            status: status.to_string(),
            error,
            repo_root: self.repo_root.to_string_lossy().to_string(),
            repo_name: self
                .repo_root
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default(),
            revision: 0,
            structural_hash: String::new(),
            updated_at_unix: 0.0,
            delta_summary: String::new(),
            graph_html_exists: html_path.is_file(),
            graph_html_path: html_path.to_string_lossy().to_string(),
            stats: GraphStatsDto::default(),
            communities: Vec::new(),
            community_edges: Vec::new(),
            expanded_nodes: Vec::new(),
            expanded_edges: Vec::new(),
            matched_count: 0,
            touched_node_count: 0,
            compute_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

pub fn normalize_rel_path(path: &str) -> String {
    let mut s = path.trim().trim_matches('"').replace('\\', "/");
    while s.starts_with("./") {
        s = s[2..].to_string();
    }
    s.trim_end_matches('/').to_ascii_lowercase()
}

fn canonical_touch_kind(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "blocked" => "blocked",
        "edit" | "write" => "edit",
        "read" => "read",
        "search" => "search",
        _ => "read",
    }
}

fn touch_priority(kind: &str) -> u8 {
    match kind {
        "blocked" => 4,
        "edit" => 3,
        "read" => 2,
        "search" => 1,
        _ => 0,
    }
}

fn merge_touch_kind(a: &'static str, b: &'static str) -> &'static str {
    if touch_priority(b) > touch_priority(a) {
        b
    } else {
        a
    }
}

fn build_touched_map(
    inputs: &[TouchedFileInput],
    norm_repo_root: &str,
) -> FxHashMap<String, &'static str> {
    let mut map: FxHashMap<String, &'static str> = FxHashMap::default();
    let prefix = if norm_repo_root.is_empty() {
        String::new()
    } else {
        format!("{norm_repo_root}/")
    };

    for item in inputs {
        let mut p = normalize_rel_path(&item.path);
        if p.is_empty() {
            continue;
        }
        if !prefix.is_empty() && p.starts_with(&prefix) {
            p = p[prefix.len()..].to_string();
        }
        let kind = canonical_touch_kind(&item.kind);
        map.entry(p)
            .and_modify(|cur| *cur = merge_touch_kind(cur, kind))
            .or_insert(kind);
    }
    map
}

fn match_touched_file<'a>(
    norm_source_file: &str,
    touched: &'a FxHashMap<String, &'static str>,
) -> Option<&'a &'static str> {
    if let Some(v) = touched.get(norm_source_file) {
        return Some(v);
    }
    for (k, v) in touched {
        if k.ends_with(norm_source_file) || norm_source_file.ends_with(k.as_str()) {
            let boundary_ok = if k.len() > norm_source_file.len() {
                k.as_bytes()[k.len() - norm_source_file.len() - 1] == b'/'
            } else if norm_source_file.len() > k.len() {
                norm_source_file.as_bytes()[norm_source_file.len() - k.len() - 1] == b'/'
            } else {
                true
            };
            if boundary_ok {
                return Some(v);
            }
        }
    }
    None
}

fn file_mtime_ns(meta: &std::fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn compact_delta(raw: &str) -> String {
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(6)
        .collect();
    let joined = lines.join(" | ");
    if joined.len() > 360 {
        format!("{}...", &joined[..357])
    } else {
        joined
    }
}
