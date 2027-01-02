#![forbid(unsafe_code)]

//! tools-find — local file search engine for SigmaOS.
//!
//! Usage:
//!   tools-find index <dir> [--db PATH] [--ext txt,md] [--max-bytes N]
//!   tools-find search <query words...> [--db PATH] [--semantic] [--top K]
//!   tools-find stats [--db PATH]
//!
//! `index` walks a directory (skipping hidden/symlink/binary/oversize
//! files), embeds each doc with a hashed bag-of-words vector, and saves a
//! SIGFIND1 index. `search` loads the index and ranks lexically (default)
//! or by cosine similarity (--semantic, uses the query's own embedding).
//! Default db: $XDG_STATE_HOME/sigmaos-tools-find/index.db
//! (fallback ~/.local/state/sigmaos-tools-find/index.db).

use sigmaos_tools_find::{scan_dir, text_embedding, SearchIndex, EMBED_DIMS};
use std::path::PathBuf;
use std::process::ExitCode;

fn default_db() -> PathBuf {
    let base = std::env::var("XDG_STATE_HOME")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.is_absolute())
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".local/state"))
        })
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join("sigmaos-tools-find").join("index.db")
}

fn opt_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn usage() -> ! {
    eprintln!("usage: tools-find index <dir> [--db PATH] [--ext csv] [--max-bytes N]");
    eprintln!("       tools-find search <query...> [--db PATH] [--semantic] [--top K]");
    eprintln!("       tools-find stats [--db PATH]");
    std::process::exit(2);
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { usage() };
    let db = opt_value(&args, "--db")
        .map(PathBuf::from)
        .unwrap_or_else(default_db);

    match cmd.as_str() {
        "index" => {
            let Some(dir) = args.get(1).map(PathBuf::from) else {
                usage()
            };
            let exts: Vec<String> = opt_value(&args, "--ext")
                .map(|s| {
                    s.split(',')
                        .map(|x| x.trim().to_lowercase())
                        .filter(|x| !x.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            let max_bytes: u64 = opt_value(&args, "--max-bytes")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1024 * 1024);
            let max_content = 64 * 1024;

            let docs = match scan_dir(&dir, &exts, max_bytes, max_content) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("tools-find: scan {}: {e}", dir.display());
                    return ExitCode::FAILURE;
                }
            };
            let mut idx = SearchIndex::new();
            for d in &docs {
                idx.index_doc(&d.path, &d.title, &d.content, d.embedding.clone());
            }
            if let Some(parent) = db.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            match idx.save_to(&db) {
                Ok(()) => {
                    println!("indexed {} files -> {}", docs.len(), db.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("tools-find: save {}: {e}", db.display());
                    ExitCode::FAILURE
                }
            }
        }
        "search" => {
            let query_parts: Vec<&String> =
                args[1..].iter().filter(|a| !a.starts_with("--")).collect();
            // --semantic/--top take values handled above; rebuild query
            // excluding flag values.
            let mut skip_next = false;
            let mut qwords: Vec<&str> = Vec::new();
            for a in &args[1..] {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if a == "--db" || a == "--top" {
                    skip_next = true;
                    continue;
                }
                if a == "--semantic" {
                    continue;
                }
                qwords.push(a);
            }
            let _ = query_parts;
            let query = qwords.join(" ");
            if query.trim().is_empty() {
                usage();
            }
            let idx = match SearchIndex::load_from(&db) {
                Ok(i) => i,
                Err(e) => {
                    eprintln!(
                        "tools-find: load {}: {e} (run `tools-find index` first)",
                        db.display()
                    );
                    return ExitCode::FAILURE;
                }
            };
            let top: usize = opt_value(&args, "--top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(10);
            let hits = if has_flag(&args, "--semantic") {
                let qemb = text_embedding(&query);
                debug_assert_eq!(qemb.len(), EMBED_DIMS);
                idx.search_semantic(&qemb, top)
            } else {
                let mut h = idx.search_lexical(&query);
                h.truncate(top);
                h
            };
            for h in &hits {
                println!(
                    "{:.3}\t{}\t{}",
                    h.score,
                    h.path.display(),
                    h.snippet.replace('\n', " ")
                );
            }
            eprintln!("# {} hit(s)", hits.len());
            ExitCode::SUCCESS
        }
        "stats" => match SearchIndex::load_from(&db) {
            Ok(idx) => {
                println!("db:      {}", db.display());
                println!("docs:    {}", idx.len());
                println!("dims:    {EMBED_DIMS}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("tools-find: load {}: {e}", db.display());
                ExitCode::FAILURE
            }
        },
        _ => usage(),
    }
}
