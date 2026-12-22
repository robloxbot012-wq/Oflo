# Auto-Graphify (Always-On)

Shared AST graph at `graphify-out/graph.json` auto-refreshes on edits (zero LLM cost).
CLI: `{CLI_PREFIX}` (apply in main chat and every subagent).

1. Use injected `[Auto-Graphify Map]` and `[Auto-Graphify Delta]` first; if unseen in this chat, run `auto seed`.
2. Before broad `read_file` or `grep_search`, run terse lookups: `def NAME`, `callers NAME`, `callees NAME`, `outline FILE`, `importers FILE`, `tests NAME`, `chain A B`, `query "Q"`, `path "A" "B"`, `section "H"` (or `local_analyze(mode="investigate")`).
3. Call `read_file` only with targeted `StartLine`/`EndLine` ranges returned by Graphify.
4. Never run full `/graphify` rebuilds unless semantic extraction on docs, PDFs, or images is explicitly needed.
