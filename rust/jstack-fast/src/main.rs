mod dialect;
mod graphify_hook;
mod hooks;
mod macros;
mod runtime;

use std::env;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("jstack-fast v1.0.0 — Native Rust JStack hot-path engine");
        eprintln!("Commands:");
        eprintln!("  jstack-fast hook <command|read|write|swarm|post-compress|track> [--host <h>] [--mode <m>]");
        eprintln!("  jstack-fast graphify-hook --host <h> --event <e> [--mode <m>]");
        eprintln!("  jstack-fast macro <skeleton|repomap|search> [...]");
        eprintln!("  jstack-fast version");
        std::process::exit(0);
    }

    match args[0].as_str() {
        "hook" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            let rest = if args.len() > 2 { &args[2..] } else { &[] };
            hooks::dispatch_hook(sub, rest);
        }
        "graphify-hook" => {
            graphify_hook::dispatch_graphify_hook(&args[1..]);
        }
        "macro" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            let rest = if args.len() > 2 { &args[2..] } else { &[] };
            macros::dispatch_macro(sub, rest);
        }
        "version" | "--version" | "-v" => {
            println!("jstack-fast 1.0.0");
        }
        "--help" | "-h" | "help" => {
            eprintln!("jstack-fast v1.0.0 — Native Rust JStack hot-path engine");
            eprintln!("Commands:");
            eprintln!("  jstack-fast hook <command|read|write|swarm|post-compress|track> [--host <h>] [--mode <m>]");
            eprintln!("  jstack-fast graphify-hook --host <h> --event <e> [--mode <m>]");
            eprintln!("  jstack-fast macro <skeleton|repomap|search> [...]");
            eprintln!("  jstack-fast version");
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
