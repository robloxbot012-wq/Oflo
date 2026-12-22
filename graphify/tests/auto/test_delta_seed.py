from __future__ import annotations

from graphify.auto.delta import (
    build_symbol_index,
    compute_structural_delta,
    fold_revisions,
    lookup_symbol_locations,
    render_file_outline,
)
from graphify.auto.seed import render_seed
from graphify.auto.models import estimate_tokens


def _make_synthetic_graph(num_files: int, syms_per_file: int, *, community_offset: int = 0) -> dict:
    nodes = []
    links = []
    for fi in range(num_files):
        fp = f"src/pkg_{fi % 8}/mod_{fi}.py"
        cid = (fi % 12) + community_offset
        for si in range(syms_per_file):
            nid = f"n_{fi}_{si}"
            nodes.append(
                {
                    "id": nid,
                    "label": f"func_{fi}_{si}",
                    "_callable": True,
                    "_origin": "ast",
                    "community": cid,
                    "community_name": f"ModuleGroup{fi % 12}",
                    "file_type": "code",
                    "source_file": fp,
                    "source_location": f"L{(si + 1) * 10}",
                }
            )
            if si > 0:
                links.append(
                    {
                        "source": nid,
                        "target": f"n_{fi}_{si - 1}",
                        "relation": "calls",
                        "source_file": fp,
                        "source_location": f"L{(si + 1) * 10 + 2}",
                    }
                )
    return {"nodes": nodes, "links": links}


def test_seed_stays_within_hard_token_cap_across_graph_sizes():
    for num_files, syms in ((10, 5), (100, 5), (500, 5)):
        g = _make_synthetic_graph(num_files, syms)
        text, tok = render_seed(
            g,
            repo_name="demo",
            revision=3,
            code_files=num_files,
            commit_sha="abcdef123456",
            token_budget=1400,
            hard_cap=1500,
        )
        assert tok == estimate_tokens(text)
        assert tok <= 1500
        assert "Auto-Graphify Map" in text
        assert "Graph-First Policy" in text
        assert "Communities:" in text
        assert "God Nodes:" in text


def test_whitespace_and_community_renumbering_produce_zero_delta():
    g1 = _make_synthetic_graph(5, 3, community_offset=0)
    # Shift line numbers (whitespace edit) AND renumber Louvain communities
    g2 = _make_synthetic_graph(5, 3, community_offset=100)
    for n in g2["nodes"]:
        n["source_location"] = "L999"

    idx1 = build_symbol_index(g1, revision=1)
    idx2 = build_symbol_index(g2, revision=2)
    assert idx1["structural_hash"] == idx2["structural_hash"]
    assert compute_structural_delta(idx1, idx2, rev=2, reason="edit") is None


def test_symbol_add_modify_remove_folding_and_cancellation():
    g1 = _make_synthetic_graph(2, 2)
    idx1 = build_symbol_index(g1, revision=1)

    # Rev 2: add temp_helper and auth_check
    g2 = _make_synthetic_graph(2, 2)
    g2["nodes"].extend(
        [
            {
                "id": "n_temp",
                "label": "temp_helper",
                "_callable": True,
                "source_file": "src/pkg_0/mod_0.py",
                "source_location": "L50",
            },
            {
                "id": "n_auth",
                "label": "auth_check",
                "_callable": True,
                "source_file": "src/pkg_0/mod_0.py",
                "source_location": "L70",
            },
        ]
    )
    idx2 = build_symbol_index(g2, revision=2)
    d2 = compute_structural_delta(idx1, idx2, rev=2, reason="edit")
    assert d2 is not None

    # Rev 3: remove temp_helper (should cancel out when folded 1->3!) and wire edge from auth_check
    g3 = _make_synthetic_graph(2, 2)
    g3["nodes"].append(
        {
            "id": "n_auth",
            "label": "auth_check",
            "_callable": True,
            "source_file": "src/pkg_0/mod_0.py",
            "source_location": "L70",
        }
    )
    g3["links"].append({"source": "n_auth", "target": "n_0_0", "relation": "calls"})
    idx3 = build_symbol_index(g3, revision=3)
    d3 = compute_structural_delta(idx2, idx3, rev=3, reason="edit")
    assert d3 is not None

    folded = fold_revisions([d2, d3], 1, 3, budget=300)
    assert estimate_tokens(folded) <= 300
    assert "auth_check" in folded
    assert "temp_helper" not in folded


def test_delta_resync_on_epoch_mismatch_or_window_overflow():
    rev = {
        "rev": 40,
        "changed_files": ["src/a.py"],
        "added_symbols": ["src/a.py:1 foo"],
        "removed_symbols": [],
        "modified_symbols": [],
        "changed_edges_summary": [],
    }
    resync_gap = fold_revisions([rev], 2, 40, stats={"code_files": 50, "nodes": 400, "edges": 900}, budget=300)
    assert "Resync" in resync_gap
    assert estimate_tokens(resync_gap) <= 300

    resync_epoch = fold_revisions([rev], 39, 40, epoch_mismatch=True, budget=300)
    assert "Resync" in resync_epoch
    assert estimate_tokens(resync_epoch) <= 300


def test_outline_and_symbol_lookup_helpers():
    g = _make_synthetic_graph(2, 3)
    idx = build_symbol_index(g, revision=1)
    outline = render_file_outline(idx, "src/pkg_0/mod_0.py")
    assert "func_0_0:10" in outline
    assert "func_0_2:30" in outline

    hits = lookup_symbol_locations(idx, "func_1_1")
    assert any("src/pkg_1/mod_1.py:20 (func_1_1)" == h for h in hits)
