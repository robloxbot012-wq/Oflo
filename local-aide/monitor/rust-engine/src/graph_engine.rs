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

const NO_FILE_IDX: u32 = u32::MAX;
const MAX_L0_COMMUNITIES: usize = 140;
const MAX_POCKET_CACHE_ENTRIES: usize = 64;

type PocketCacheKey = (i32, Vec<usize>);
type PocketCoords = Vec<(f32, f32)>;

#[derive(Debug, Clone)]
struct InternedFile {
    raw: String,
    norm: String,
}

#[derive(Debug, Clone)]
struct CachedSymbol {
    id: String,
    label: String,
    label_lower: String,
    community_id: i32,
    file_idx: u32,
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
    intra_link_indices: Vec<usize>,
    cross_link_indices: Vec<usize>,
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
    delta_mtime_ns: u128,
    repo_name: String,
    revision: u64,
    structural_hash: String,
    updated_at_unix: f64,
    code_files: usize,
    delta_summary: String,
    graph_html_exists: bool,
    graph_html_path: String,
    files: Vec<InternedFile>,
    symbols: Vec<CachedSymbol>,
    links: Vec<CachedLink>,
    communities: Vec<CachedCommunity>,
    community_edges: Vec<CachedCommunityEdge>,
    comm_id_to_idx: FxHashMap<i32, usize>,
    pocket_cache: FxHashMap<PocketCacheKey, PocketCoords>,
    seed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProjectionCacheKey {
    graph_generation: u64,
    expanded_communities: Vec<i32>,
    query_lower: String,
    canonical_touched: Vec<(String, &'static str)>,
    touched_only: bool,
    max_sym: usize,
}

struct CommCandidate {
    comm_idx: usize,
    id: i32,
    expanded: bool,
    touched: bool,
    touch_kind: &'static str,
    touched_count: usize,
    search_matched: bool,
    node_count: usize,
}

pub struct GraphEngine {
    repo_root: PathBuf,
    norm_repo_root: String,
    cached: Option<CachedGraph>,
    graph_generation: u64,
    last_failed_sig: Option<(u128, u64)>,
    last_failed_err: Option<String>,
    last_projection: Option<(ProjectionCacheKey, GraphProjectionDto)>,
}

impl GraphEngine {
    pub fn new(repo_root: &str) -> Self {
        let trimmed = repo_root.trim().trim_end_matches(['\\', '/']);
        let norm = normalize_rel_path(trimmed);
        Self {
            repo_root: PathBuf::from(trimmed),
            norm_repo_root: norm,
            cached: None,
            graph_generation: 0,
            last_failed_sig: None,
            last_failed_err: None,
            last_projection: None,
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
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.cached = None;
                self.last_failed_sig = None;
                self.last_failed_err = None;
                self.last_projection = None;
                self.graph_generation = self.graph_generation.wrapping_add(1);
                return self.empty_projection("missing", None, false, start);
            }
            Err(err) => {
                let err_msg = format!("Failed to stat graph.json: {err}");
                if self.cached.is_some() {
                    return self.project_or_memoized(req, true, Some(err_msg), start);
                }
                return self.empty_projection("error", Some(err_msg), false, start);
            }
        };

        let graph_mtime_ns = file_mtime_ns(&graph_meta);
        let graph_size = graph_meta.len();
        let graph_sig = (graph_mtime_ns, graph_size);
        let auto_mtime_ns = std::fs::metadata(&auto_path)
            .map(|m| file_mtime_ns(&m))
            .unwrap_or(0);
        let delta_mtime_ns = std::fs::metadata(&delta_path)
            .map(|m| file_mtime_ns(&m))
            .unwrap_or(0);
        let html_exists = html_path.is_file();

        let graph_changed = req.force_reload
            || match &self.cached {
                None => true,
                Some(c) => c.graph_mtime_ns != graph_mtime_ns || c.graph_size != graph_size,
            };

        let mut stale = false;
        let mut stale_error: Option<String> = None;

        if graph_changed {
            if !req.force_reload && self.last_failed_sig == Some(graph_sig) {
                let err = self
                    .last_failed_err
                    .clone()
                    .unwrap_or_else(|| "Invalid graph.json".to_string());
                if self.cached.is_some() {
                    stale = true;
                    stale_error = Some(err);
                } else {
                    return self.empty_projection("error", Some(err), false, start);
                }
            } else {
                match self.load_graph(
                    &graph_path,
                    &auto_path,
                    &delta_path,
                    &html_path,
                    graph_mtime_ns,
                    graph_size,
                    auto_mtime_ns,
                    delta_mtime_ns,
                    html_exists,
                ) {
                    Ok(loaded) => {
                        self.cached = Some(loaded);
                        self.last_failed_sig = None;
                        self.last_failed_err = None;
                        self.graph_generation = self.graph_generation.wrapping_add(1);
                        self.last_projection = None;
                    }
                    Err(err) => {
                        self.last_failed_sig = Some(graph_sig);
                        self.last_failed_err = Some(err.clone());
                        if self.cached.is_some() {
                            stale = true;
                            stale_error = Some(err);
                        } else {
                            return self.empty_projection("error", Some(err), false, start);
                        }
                    }
                }
            }
        } else {
            self.last_failed_sig = None;
            self.last_failed_err = None;
            let sidecar_changed = self.cached.as_ref().is_some_and(|c| {
                c.auto_mtime_ns != auto_mtime_ns
                    || c.delta_mtime_ns != delta_mtime_ns
                    || c.graph_html_exists != html_exists
            });
            if sidecar_changed {
                self.refresh_sidecars_in_place(
                    &auto_path,
                    &delta_path,
                    auto_mtime_ns,
                    delta_mtime_ns,
                    html_exists,
                );
            }
        }

        if self.cached.is_none() {
            return self.empty_projection("missing", None, false, start);
        }

        self.project_or_memoized(req, stale, stale_error, start)
    }

    fn default_repo_name(&self) -> String {
        self.repo_root
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "repo".to_string())
    }

    fn refresh_sidecars_in_place(
        &mut self,
        auto_path: &Path,
        delta_path: &Path,
        auto_mtime_ns: u128,
        delta_mtime_ns: u128,
        html_exists: bool,
    ) {
        let fallback_repo_name = self.default_repo_name();
        let Some(cached) = self.cached.as_mut() else {
            return;
        };
        let mut changed = false;

        if cached.auto_mtime_ns != auto_mtime_ns {
            if auto_mtime_ns == 0 {
                cached.auto_mtime_ns = 0;
                cached.repo_name = fallback_repo_name;
                cached.revision = 0;
                cached.structural_hash.clear();
                cached.updated_at_unix = 0.0;
                cached.code_files = cached.files.len();
                changed = true;
            } else if let Some(auto_state) = std::fs::read(auto_path)
                .ok()
                .and_then(|b| serde_json::from_slice::<RawAutoState>(&b).ok())
            {
                cached.auto_mtime_ns = auto_mtime_ns;
                cached.repo_name = if !auto_state.repo_name.is_empty() {
                    auto_state.repo_name
                } else {
                    fallback_repo_name
                };
                cached.revision = auto_state.revision;
                cached.structural_hash = auto_state.structural_hash;
                cached.updated_at_unix = auto_state.updated_at;
                cached.code_files = if auto_state.stats.code_files > 0 {
                    auto_state.stats.code_files
                } else {
                    cached.files.len()
                };
                changed = true;
            }
        }

        if cached.delta_mtime_ns != delta_mtime_ns {
            if delta_mtime_ns == 0 {
                cached.delta_mtime_ns = 0;
                cached.delta_summary.clear();
                changed = true;
            } else if let Ok(raw_delta) = std::fs::read_to_string(delta_path) {
                cached.delta_mtime_ns = delta_mtime_ns;
                cached.delta_summary = compact_delta(&raw_delta);
                changed = true;
            }
        }

        if cached.graph_html_exists != html_exists {
            cached.graph_html_exists = html_exists;
            changed = true;
        }

        if changed {
            self.graph_generation = self.graph_generation.wrapping_add(1);
            self.last_projection = None;
        }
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
        delta_mtime_ns: u128,
        html_exists: bool,
    ) -> Result<CachedGraph, String> {
        let raw_graph: RawGraphFile = {
            let raw_bytes =
                std::fs::read(graph_path).map_err(|e| format!("Failed to read graph.json: {e}"))?;
            serde_json::from_slice(&raw_bytes)
                .map_err(|e| format!("Invalid graph.json schema: {e}"))?
        };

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
            self.default_repo_name()
        };

        let mut id_to_idx: FxHashMap<String, usize> =
            FxHashMap::with_capacity_and_hasher(raw_graph.nodes.len(), Default::default());
        let mut symbols: Vec<CachedSymbol> = Vec::with_capacity(raw_graph.nodes.len());
        let mut comm_names: FxHashMap<i32, String> = FxHashMap::default();
        let mut files: Vec<InternedFile> = Vec::new();
        let mut file_intern: FxHashMap<String, u32> = FxHashMap::default();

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
            let file_idx = if n.source_file.is_empty() {
                NO_FILE_IDX
            } else if let Some(&existing) = file_intern.get(&n.source_file) {
                existing
            } else {
                let new_idx = files.len() as u32;
                let norm = normalize_rel_path(&n.source_file);
                file_intern.insert(n.source_file.clone(), new_idx);
                files.push(InternedFile {
                    raw: n.source_file,
                    norm,
                });
                new_idx
            };

            id_to_idx.insert(n.id.clone(), idx);
            symbols.push(CachedSymbol {
                id: n.id,
                label,
                label_lower,
                community_id: cid,
                file_idx,
                source_location: n.source_location,
                file_type: n.file_type,
                callable: n.callable,
                degree: 0,
            });
        }
        drop(file_intern);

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
            let mut file_counts: FxHashMap<u32, usize> = FxHashMap::default();
            let mut best_sym_idx = members[0];
            for &mi in &members {
                let s = &symbols[mi];
                if s.file_idx != NO_FILE_IDX {
                    *file_counts.entry(s.file_idx).or_insert(0) += 1;
                }
                if s.degree > symbols[best_sym_idx].degree {
                    best_sym_idx = mi;
                }
            }
            let mut ranked_files: Vec<(u32, usize)> = file_counts.into_iter().collect();
            ranked_files.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| files[a.0 as usize].raw.cmp(&files[b.0 as usize].raw))
            });
            let file_count = ranked_files.len();
            let top_files: Vec<String> = ranked_files
                .iter()
                .take(5)
                .map(|&(fi, _)| files[fi as usize].raw.clone())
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
                intra_link_indices: Vec::new(),
                cross_link_indices: Vec::new(),
                file_count,
                top_files,
                x: 0.5,
                y: 0.5,
                radius,
            });
        }

        // Pre-index per-community links and aggregate inter-community edges with FxHashMap.
        let mut inter_edges: FxHashMap<(i32, i32), u32> = FxHashMap::default();
        for (link_idx, l) in links.iter().enumerate() {
            let ca = symbols[l.src_idx].community_id;
            let cb = symbols[l.dst_idx].community_id;
            if ca == cb {
                if let Some(&cidx) = comm_id_to_idx.get(&ca) {
                    communities[cidx].intra_link_indices.push(link_idx);
                }
                continue;
            }
            if let Some(&cidx) = comm_id_to_idx.get(&ca) {
                communities[cidx].cross_link_indices.push(link_idx);
            }
            let key = if ca < cb { (ca, cb) } else { (cb, ca) };
            *inter_edges.entry(key).or_insert(0) += 1;
        }

        let mut sorted_inter_edges: Vec<((i32, i32), u32)> = inter_edges.into_iter().collect();
        sorted_inter_edges.sort_unstable_by_key(|&(k, _)| k);

        let mut layout_edges: Vec<LayoutEdgeInput> = Vec::with_capacity(sorted_inter_edges.len());
        let mut community_edges: Vec<CachedCommunityEdge> =
            Vec::with_capacity(sorted_inter_edges.len());
        for ((ca, cb), weight) in sorted_inter_edges {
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
            files.len()
        };

        Ok(CachedGraph {
            graph_mtime_ns,
            graph_size,
            auto_mtime_ns,
            delta_mtime_ns,
            repo_name,
            revision: auto_state.revision,
            structural_hash: auto_state.structural_hash,
            updated_at_unix: auto_state.updated_at,
            code_files,
            delta_summary,
            graph_html_exists: html_exists,
            graph_html_path: html_path.to_string_lossy().to_string(),
            files,
            symbols,
            links,
            communities,
            community_edges,
            comm_id_to_idx,
            pocket_cache: FxHashMap::default(),
            seed,
        })
    }

    fn project_or_memoized(
        &mut self,
        req: &GraphProjectionRequest,
        stale: bool,
        error: Option<String>,
        start: Instant,
    ) -> GraphProjectionDto {
        let query_lower = req.search_query.trim().to_ascii_lowercase();
        let mut expanded_communities = req.expanded_communities.clone();
        expanded_communities.sort_unstable();
        expanded_communities.dedup();
        let max_sym = req.max_symbols_per_community.clamp(16, 400);

        let touched_map = build_touched_map(&req.touched_files, &self.norm_repo_root);
        let mut canonical_touched: Vec<(String, &'static str)> =
            touched_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        canonical_touched.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let key = ProjectionCacheKey {
            graph_generation: self.graph_generation,
            expanded_communities,
            query_lower,
            canonical_touched,
            touched_only: req.touched_only,
            max_sym,
        };

        if let Some((cached_key, cached_dto)) = &self.last_projection {
            if cached_key == &key {
                let mut dto = cached_dto.clone();
                dto.stale = stale;
                dto.error = error;
                dto.compute_ms = start.elapsed().as_secs_f64() * 1000.0;
                return dto;
            }
        }

        let Some(graph) = self.cached.as_mut() else {
            return self.empty_projection("missing", error, stale, start);
        };

        let mut base_dto = project_cached(graph, &self.repo_root, &key, &touched_map);
        self.last_projection = Some((key, base_dto.clone()));
        base_dto.stale = stale;
        base_dto.error = error;
        base_dto.compute_ms = start.elapsed().as_secs_f64() * 1000.0;
        base_dto
    }

    fn empty_projection(
        &self,
        status: &str,
        error: Option<String>,
        stale: bool,
        start: Instant,
    ) -> GraphProjectionDto {
        let html_path = self.repo_root.join("graphify-out").join("graph.html");
        GraphProjectionDto {
            ok: status != "error",
            status: status.to_string(),
            error,
            stale,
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

fn project_cached(
    graph: &mut CachedGraph,
    repo_root: &Path,
    key: &ProjectionCacheKey,
    touched_map: &FxHashMap<String, &'static str>,
) -> GraphProjectionDto {
    let has_query = !key.query_lower.is_empty();
    let expanded_set: FxHashSet<i32> = key.expanded_communities.iter().copied().collect();

    // Evaluate touched status and path search match once per interned file.
    let mut file_touch_kind: Vec<&'static str> = vec![""; graph.files.len()];
    let mut file_search_hit: Vec<bool> = vec![false; graph.files.len()];
    if !touched_map.is_empty() || has_query {
        for (fi, f) in graph.files.iter().enumerate() {
            if !touched_map.is_empty() && !f.norm.is_empty() {
                if let Some(kind) = match_touched_file(&f.norm, touched_map) {
                    file_touch_kind[fi] = kind;
                }
            }
            if has_query && f.norm.contains(&key.query_lower) {
                file_search_hit[fi] = true;
            }
        }
    }

    let mut sym_touch_kind: Vec<&'static str> = vec![""; graph.symbols.len()];
    let mut sym_search_hit: Vec<bool> = vec![false; graph.symbols.len()];
    let mut total_touched_nodes = 0usize;
    let mut total_matched_nodes = 0usize;

    for (idx, sym) in graph.symbols.iter().enumerate() {
        let fi = sym.file_idx;
        if fi != NO_FILE_IDX && !touched_map.is_empty() {
            let kind = file_touch_kind[fi as usize];
            if !kind.is_empty() {
                sym_touch_kind[idx] = kind;
                total_touched_nodes += 1;
            }
        }
        if has_query
            && (sym.label_lower.contains(&key.query_lower)
                || (fi != NO_FILE_IDX && file_search_hit[fi as usize]))
        {
            sym_search_hit[idx] = true;
            total_matched_nodes += 1;
        }
    }

    let mut touched_comms: FxHashSet<i32> = FxHashSet::default();
    let mut candidates: Vec<CommCandidate> = Vec::with_capacity(graph.communities.len());

    for (comm_idx, comm) in graph.communities.iter().enumerate() {
        let mut touched_count = 0usize;
        let mut best_kind: &'static str = "";
        let mut comm_matched = has_query && comm.name_lower.contains(&key.query_lower);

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
        if key.touched_only && !touched {
            continue;
        }

        candidates.push(CommCandidate {
            comm_idx,
            id: comm.id,
            expanded: expanded_set.contains(&comm.id),
            touched,
            touch_kind: best_kind,
            touched_count,
            search_matched: comm_matched,
            node_count: comm.member_indices.len(),
        });
    }

    // For giant monorepos (e.g. 1,700+ communities), truncate lightweight candidates
    // before cloning CommunityNodeDto strings so L0 stays fast and allocation-light.
    if !key.touched_only && candidates.len() > MAX_L0_COMMUNITIES {
        let cmp = |a: &CommCandidate, b: &CommCandidate| {
            b.expanded
                .cmp(&a.expanded)
                .then_with(|| b.touched.cmp(&a.touched))
                .then_with(|| b.search_matched.cmp(&a.search_matched))
                .then_with(|| b.node_count.cmp(&a.node_count))
                .then_with(|| a.id.cmp(&b.id))
        };
        candidates.select_nth_unstable_by(MAX_L0_COMMUNITIES, cmp);
        candidates.truncate(MAX_L0_COMMUNITIES);
        candidates.sort_by(cmp);
    }

    let mut visible_comm_ids: FxHashSet<i32> =
        FxHashSet::with_capacity_and_hasher(candidates.len(), Default::default());
    let mut communities_out: Vec<CommunityNodeDto> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let comm = &graph.communities[cand.comm_idx];
        visible_comm_ids.insert(comm.id);
        communities_out.push(CommunityNodeDto {
            id: comm.id,
            name: comm.name.clone(),
            node_count: cand.node_count,
            file_count: comm.file_count,
            x: comm.x,
            y: comm.y,
            radius: comm.radius,
            expanded: cand.expanded,
            touched_by_chat: cand.touched,
            touch_kind: cand.touch_kind.to_string(),
            touched_count: cand.touched_count,
            search_matched: cand.search_matched,
            top_files: comm.top_files.clone(),
        });
    }

    let community_edges_out: Vec<CommunityEdgeDto> = graph
        .community_edges
        .iter()
        .filter(|e| {
            visible_comm_ids.contains(&e.src_comm_id) && visible_comm_ids.contains(&e.dst_comm_id)
        })
        .map(|e| CommunityEdgeDto {
            source_id: e.src_comm_id,
            target_id: e.dst_comm_id,
            weight: e.weight,
            touched: touched_comms.contains(&e.src_comm_id)
                || touched_comms.contains(&e.dst_comm_id),
        })
        .collect();

    // L1 expanded communities (already sorted and deduplicated in `key.expanded_communities`).
    let mut expanded_nodes: Vec<SymbolNodeDto> = Vec::new();
    let mut included_sym_indices: FxHashSet<usize> = FxHashSet::default();
    let mut expanded_comm_indices: Vec<usize> =
        Vec::with_capacity(key.expanded_communities.len());

    for &cid in &key.expanded_communities {
        let Some(&cidx) = graph.comm_id_to_idx.get(&cid) else {
            continue;
        };
        expanded_comm_indices.push(cidx);

        let mut ranked: Vec<usize> = graph.communities[cidx]
            .member_indices
            .iter()
            .copied()
            .filter(|&mi| !key.touched_only || !sym_touch_kind[mi].is_empty())
            .collect();

        ranked.sort_by(|&a, &b| {
            let ta = !sym_touch_kind[a].is_empty();
            let tb = !sym_touch_kind[b].is_empty();
            tb.cmp(&ta)
                .then_with(|| sym_search_hit[b].cmp(&sym_search_hit[a]))
                .then_with(|| graph.symbols[b].degree.cmp(&graph.symbols[a].degree))
                .then_with(|| graph.symbols[a].id.cmp(&graph.symbols[b].id))
        });
        ranked.truncate(key.max_sym);

        for &sym_idx in &ranked {
            included_sym_indices.insert(sym_idx);
        }

        let pocket_key = (cid, ranked.clone());
        let coords = if let Some(cached_coords) = graph.pocket_cache.get(&pocket_key) {
            cached_coords.clone()
        } else {
            let comm = &graph.communities[cidx];
            let mut local_idx_map: FxHashMap<usize, usize> =
                FxHashMap::with_capacity_and_hasher(ranked.len(), Default::default());
            let mut local_nodes: Vec<LayoutNodeInput> = Vec::with_capacity(ranked.len());
            for (li, &sym_idx) in ranked.iter().enumerate() {
                local_idx_map.insert(sym_idx, li);
                local_nodes.push(LayoutNodeInput {
                    stable_id: fnv1a_64(graph.symbols[sym_idx].id.as_bytes()),
                    radius: 0.01,
                });
            }

            let mut local_edges: Vec<LayoutEdgeInput> = Vec::new();
            for &link_idx in &comm.intra_link_indices {
                let link = &graph.links[link_idx];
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
            let computed = compute_local_pocket_layout(
                &local_nodes,
                &local_edges,
                comm.x,
                comm.y,
                pocket_r,
                graph.seed ^ (cid as i64 as u64),
            );
            if graph.pocket_cache.len() >= MAX_POCKET_CACHE_ENTRIES {
                graph.pocket_cache.clear();
            }
            graph.pocket_cache.insert(pocket_key, computed.clone());
            computed
        };

        for (&sym_idx, (x, y)) in ranked.iter().zip(coords) {
            let sym = &graph.symbols[sym_idx];
            let tk = sym_touch_kind[sym_idx];
            let source_file = if sym.file_idx != NO_FILE_IDX {
                graph.files[sym.file_idx as usize].raw.clone()
            } else {
                String::new()
            };
            expanded_nodes.push(SymbolNodeDto {
                id: sym.id.clone(),
                label: sym.label.clone(),
                community_id: sym.community_id,
                source_file,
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
        for &cidx in &expanded_comm_indices {
            let comm = &graph.communities[cidx];
            for &link_idx in comm
                .intra_link_indices
                .iter()
                .chain(comm.cross_link_indices.iter())
            {
                let link = &graph.links[link_idx];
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
    }

    GraphProjectionDto {
        ok: true,
        status: "ready".to_string(),
        error: None,
        stale: false,
        repo_root: repo_root.to_string_lossy().to_string(),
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
        compute_ms: 0.0,
    }
}

pub fn normalize_rel_path(path: &str) -> String {
    let mut s = path.trim().trim_matches('"');
    loop {
        if let Some(rest) = s.strip_prefix("./") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix(".\\") {
            s = rest;
        } else {
            break;
        }
    }
    s = s.trim_end_matches(['/', '\\']);
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == '\\' {
            out.push('/');
        } else {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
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

fn match_touched_file(
    norm_source_file: &str,
    touched: &FxHashMap<String, &'static str>,
) -> Option<&'static str> {
    let mut best: &'static str = "";
    if let Some(&v) = touched.get(norm_source_file) {
        best = merge_touch_kind(best, v);
        if best == "blocked" {
            return Some(best);
        }
    }
    for (k, &v) in touched {
        if k.as_str() == norm_source_file {
            continue;
        }
        if k.ends_with(norm_source_file) || norm_source_file.ends_with(k.as_str()) {
            let boundary_ok = if k.len() > norm_source_file.len() {
                k.as_bytes()[k.len() - norm_source_file.len() - 1] == b'/'
            } else if norm_source_file.len() > k.len() {
                norm_source_file.as_bytes()[norm_source_file.len() - k.len() - 1] == b'/'
            } else {
                true
            };
            if boundary_ok {
                best = merge_touch_kind(best, v);
                if best == "blocked" {
                    return Some(best);
                }
            }
        }
    }
    if best.is_empty() {
        None
    } else {
        Some(best)
    }
}

fn file_mtime_ns(meta: &std::fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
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
        let cut = floor_char_boundary(&joined, 357);
        format!("{}...", &joined[..cut])
    } else {
        joined
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TelemetryConfig;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_repo(tag: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("jstack-ge-{tag}-{nanos}-{seq}"));
        fs::create_dir_all(dir.join("graphify-out")).unwrap();
        dir
    }

    fn sample_graph_json() -> &'static str {
        r#"{
          "nodes": [
            {"id":"n1","label":"Alpha","community":1,"community_name":"Core","source_file":"src/core/alpha.rs","source_location":"L1","_callable":true},
            {"id":"n2","label":"Beta","community":1,"community_name":"Core","source_file":"src/core/alpha.rs","source_location":"L20","_callable":true},
            {"id":"n3","label":"Gamma","community":2,"community_name":"Edge","source_file":"src/edge/gamma.rs","source_location":"L5","_callable":false}
          ],
          "links": [
            {"source":"n1","target":"n2","relation":"calls","weight":2.0},
            {"source":"n2","target":"n3","relation":"imports","weight":1.0}
          ]
        }"#
    }

    fn base_req() -> GraphProjectionRequest {
        GraphProjectionRequest {
            expanded_communities: Vec::new(),
            search_query: String::new(),
            touched_files: Vec::new(),
            touched_only: false,
            force_reload: false,
            max_symbols_per_community: 160,
        }
    }

    #[test]
    fn compact_delta_truncates_utf8_safely() {
        // Place multi-byte UTF-8 arrows and CJK characters directly across byte index 357.
        let line = format!("{}→→→日本語🔥end", "a".repeat(355));
        let out = compact_delta(&line);
        assert!(out.ends_with("..."));
        assert!(out.len() <= 360);
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
    }

    #[test]
    fn normalize_rel_path_single_pass_cases() {
        assert_eq!(normalize_rel_path(r#" "./.\Src\Core/App.RS/" "#), "src/core/app.rs");
        assert_eq!(normalize_rel_path("./"), "");
        assert_eq!(normalize_rel_path(r".\"), "");
        assert_eq!(normalize_rel_path("C:\\Repo\\File.rs"), "c:/repo/file.rs");
    }

    #[test]
    fn match_touched_file_folds_deterministically_by_priority() {
        let mut map: FxHashMap<String, &'static str> = FxHashMap::default();
        map.insert("src/core/alpha.rs".to_string(), "read");
        map.insert("workspace/src/core/alpha.rs".to_string(), "blocked");
        map.insert("alpha.rs".to_string(), "search");
        assert_eq!(match_touched_file("src/core/alpha.rs", &map), Some("blocked"));

        let mut map2: FxHashMap<String, &'static str> = FxHashMap::default();
        map2.insert("alpha.rs".to_string(), "search");
        map2.insert("core/alpha.rs".to_string(), "edit");
        map2.insert("notcore/alpha.rs".to_string(), "blocked");
        assert_eq!(match_touched_file("src/core/alpha.rs", &map2), Some("edit"));
    }

    #[test]
    fn corrupt_graph_retains_last_known_good_and_self_heals() {
        let dir = temp_repo("corrupt");
        let out = dir.join("graphify-out");
        fs::write(out.join("graph.json"), sample_graph_json()).unwrap();
        fs::write(
            out.join("auto_state.json"),
            r#"{"repo_name":"demo","revision":1,"structural_hash":"h1","updated_at":10.0,"stats":{"code_files":2}}"#,
        )
        .unwrap();

        let mut engine = GraphEngine::new(&dir.to_string_lossy());
        let req = base_req();

        let p1 = engine.sync_and_project(&req);
        assert!(p1.ok);
        assert!(!p1.stale);
        assert!(p1.error.is_none());
        assert_eq!(p1.stats.total_nodes, 3);
        assert_eq!(p1.communities.len(), 2);

        // Write truncated / corrupt mid-write graph.json with different size.
        fs::write(out.join("graph.json"), "{\"nodes\":[{\"id\":\"broken").unwrap();
        let p2 = engine.sync_and_project(&req);
        assert!(p2.ok);
        assert_eq!(p2.status, "ready");
        assert!(p2.stale);
        assert!(p2.error.is_some());
        assert_eq!(p2.stats.total_nodes, 3);
        assert_eq!(p2.communities.len(), 2);
        assert!(engine.last_failed_sig.is_some());

        // Second poll with identical broken sig still returns stale projection without wiping cache.
        let p3 = engine.sync_and_project(&req);
        assert!(p3.stale);
        assert!(p3.error.is_some());
        assert_eq!(p3.stats.total_nodes, 3);

        // Repair graph.json (different size from broken and initial via extra whitespace).
        fs::write(
            out.join("graph.json"),
            format!("{}   ", sample_graph_json()),
        )
        .unwrap();
        let p4 = engine.sync_and_project(&req);
        assert!(p4.ok);
        assert!(!p4.stale);
        assert!(p4.error.is_none());
        assert!(engine.last_failed_sig.is_none());
        assert_eq!(p4.stats.total_nodes, 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_refresh_updates_in_place_without_rebuilding_graph() {
        let dir = temp_repo("sidecar");
        let out = dir.join("graphify-out");
        fs::write(out.join("graph.json"), sample_graph_json()).unwrap();
        fs::write(
            out.join("auto_state.json"),
            r#"{"repo_name":"demo","revision":1,"structural_hash":"h1","updated_at":10.0,"stats":{"code_files":2}}"#,
        )
        .unwrap();
        fs::write(out.join(".auto_latest_delta.md"), "delta v1").unwrap();

        let mut engine = GraphEngine::new(&dir.to_string_lossy());
        let mut req = base_req();
        req.expanded_communities = vec![1];
        let p1 = engine.sync_and_project(&req);
        assert_eq!(p1.revision, 1);
        assert_eq!(p1.delta_summary, "delta v1");
        let pocket_entries_before = engine.cached.as_ref().unwrap().pocket_cache.len();
        assert_eq!(pocket_entries_before, 1);

        // Ensure sidecar mtime strictly advances without touching graph.json.
        std::thread::sleep(std::time::Duration::from_millis(25));
        fs::write(
            out.join("auto_state.json"),
            r#"{"repo_name":"demo-v2","revision":2,"structural_hash":"h2","updated_at":20.0,"stats":{"code_files":5}}"#,
        )
        .unwrap();
        fs::write(out.join(".auto_latest_delta.md"), "delta v2 → updated").unwrap();

        let p2 = engine.sync_and_project(&req);
        assert_eq!(p2.revision, 2);
        assert_eq!(p2.repo_name, "demo-v2");
        assert_eq!(p2.delta_summary, "delta v2 → updated");
        assert_eq!(p2.stats.code_files, 5);
        // Pocket cache survives because CachedGraph was refreshed in-place instead of rebuilt.
        assert_eq!(engine.cached.as_ref().unwrap().pocket_cache.len(), 1);
        assert_eq!(p1.communities[0].x, p2.communities[0].x);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn expanded_communities_dedup_sort_and_projection_memoization() {
        let dir = temp_repo("expand");
        let out = dir.join("graphify-out");
        fs::write(out.join("graph.json"), sample_graph_json()).unwrap();

        let mut engine = GraphEngine::new(&dir.to_string_lossy());
        let mut req_a = base_req();
        req_a.expanded_communities = vec![2, 1, 2];

        let mut req_b = base_req();
        req_b.expanded_communities = vec![1, 2];

        let pa = engine.sync_and_project(&req_a);
        let pb = engine.sync_and_project(&req_b);

        assert_eq!(pa.expanded_nodes.len(), 3);
        assert_eq!(pa.expanded_edges.len(), 2);
        assert_eq!(pb.expanded_nodes.len(), 3);
        assert_eq!(pb.expanded_edges.len(), 2);
        assert_eq!(
            pa.expanded_nodes.iter().map(|n| &n.id).collect::<Vec<_>>(),
            pb.expanded_nodes.iter().map(|n| &n.id).collect::<Vec<_>>()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_config_accepts_partial_json() {
        let cfg: TelemetryConfig = serde_json::from_str("{}").unwrap();
        assert!(cfg.local_aide_state_dir.is_empty());
        assert!(cfg.graphify_home_dir.is_empty());
        assert!(cfg.antigravity_brain_dir.is_empty());
        assert_eq!(cfg.max_log_lines, 120);
        assert_eq!(cfg.window_minutes, 1440);
    }
}
