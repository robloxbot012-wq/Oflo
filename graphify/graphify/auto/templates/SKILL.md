---
name: auto-graphify
description: "Shared auto-updating codebase graph (AST-only). Invoke for manual semantic extraction (docs/PDFs/images), HTML/wiki export, or auto-graphify status."
---

# Auto-Graphify

Auto-Graphify keeps one shared knowledge graph at `graphify-out/graph.json` per repository, automatically updated on code edits and turn starts with zero LLM cost and shared across all Antigravity and Cursor conversations.

## Fast Graph-First Commands (Preferred Over Raw File Reads)

```text
{CLI_PREFIX} def NAME                 # symbol definition file:line
{CLI_PREFIX} callers NAME             # callers (cross-checked with rg)
{CLI_PREFIX} callees NAME             # callees of NAME
{CLI_PREFIX} outline FILE             # file symbols with line numbers
{CLI_PREFIX} importers FILE           # files importing FILE
{CLI_PREFIX} chain FROM TO            # call path from FROM to TO
{CLI_PREFIX} tests NAME               # tests covering NAME
{CLI_PREFIX} query "QUESTION"         # scoped subgraph for cross-file questions
{CLI_PREFIX} section "HEADING"        # exact markdown section text
```

## Auto-Graphify Management Commands

```text
{CLI_PREFIX} auto status              # inspect plugin, hooks, and current repo graph state
{CLI_PREFIX} auto seed                # print the compact <=1,500-token structural map
{CLI_PREFIX} auto delta               # print latest <=300-token symbol delta
{CLI_PREFIX} auto refresh             # force an immediate AST refresh (no LLM cost)
{CLI_PREFIX} install-auto --targets antigravity,cursor --cleanup-legacy
{CLI_PREFIX} uninstall-auto --targets antigravity,cursor
```

## Explicit Semantic Extraction and Visual Exports

Auto-updates are AST-only (zero API/LLM cost). Run explicit exports or full semantic extraction only when needed:
- HTML visualization: `{CLI_PREFIX} export html`
- Agent wiki: `{CLI_PREFIX} export wiki`
- Full semantic extraction (docs, PDFs, images): `{CLI_PREFIX} extract .`
