# Offload

Pure-Rust local AI offloading stack (`oflo-core`, `jstack-fast`, `oflo-mcp`) + Auto-Graphify (`graphify/`).

- **On-demand project guide:** Call `local_analyze(mode="project_guide", topic="build|architecture|routing|graphify|safety|evals")` when you need detailed commands, module maps, or safety rules. Do not load full manuals upfront.
- **Shell:** Windows PowerShell 5.1 only (never use `&&` or `||`; chain with `;` and check `$LASTEXITCODE`).
- **Graph-first:** Query `graphify-out/cues.gidx` via `local_analyze(mode="graph_cues")` or targeted slices (`<=120` lines) instead of full-file reads.
- **Honesty:** Report only real measured test counts, latencies, and errors (`No False Data`).
- **Routing & Token Accounting:** Routing is 100% automatic; triage and plugin overhead never count toward saved tokens.
