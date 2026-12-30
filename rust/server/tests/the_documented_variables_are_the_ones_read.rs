//! The deployment guide's variable list is a claim; this checks it.
//!
//! `docs/DEPLOYMENT-GUIDE.md` says "Every variable the server binary reads is
//! listed below". That sentence was there before, phrased as "Only the
//! variables listed below are consumed by the server binary", and it was wrong
//! by twenty-four: among the missing were `KUMBUKUMBU_RAG_QDRANT_URL`, which is
//! the difference between a durable store and one that keeps nothing, and three
//! switches that are the only way to start a server that is refusing to start.
//!
//! An operator cannot find a variable that is only in the source. A refusal
//! names its own switch in the message it dies with, so the crash is survivable
//! either way — but the list is what somebody reads BEFORE deploying, and a
//! list that is quietly incomplete is worse than no list, because it is read as
//! complete.
//!
//! Hand-auditing it does not work: the first pass at this table was made by
//! grepping for `env::var("…")` and missed nine variables read through
//! `env_usize`, `env_u64` and a `truthy` closure, which take the name as an
//! argument. So the rule here is syntactic and indirection-proof — it looks at
//! the NAME wherever it is written, not at the call that consumes it.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Documented but read by something other than a literal env lookup, so the
/// scan below cannot see it. One entry, with its reason.
const READ_ELSEWHERE: &[(&str, &str)] = &[
    (
        "RUST_LOG",
        "read by tracing-subscriber's EnvFilter::from_default_env(), which holds \
         the name itself",
    ),
    (
        "ORT_DYLIB_PATH",
        "read by the `ort` crate, which loads ONNX Runtime dynamically. It belongs \
         in the guide because an operator has to set it, and it cannot be scanned \
         for because no line in this repository mentions it",
    ),
];

/// Prefixes under which the shared crate's `Selection` reads its variables.
/// The server names only the prefix; the suffixes are
/// `kumbukumbu_rag_core::Selection::VARIABLES`, so the full names are rebuilt
/// here instead of being copied.
const SELECTION_PREFIXES: &[&str] = &["KUMBUKUMBU_RAG_EMBEDDING"];

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is <repo>/rust/server.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the server crate sits two levels below the repository root")
        .to_path_buf()
}

/// Every `.rs` under `dir`, recursively.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("a readable directory entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The source as it ships, with the test scaffolding cut off.
///
/// Every scanned file puts its `#[cfg(test)] mod tests` last, so truncating at
/// the first occurrence is exact. It matters: the reranker's test helper reads
/// `KUMBUKUMBU_RAG_RERANK_MODEL_DIR` to work around a model that will not mmap
/// on a 9p mount, and a variable that only a test reads is not a variable an
/// operator configures.
fn shipped_code(path: &Path) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    match text.find("#[cfg(test)]") {
        Some(at) => text[..at].to_string(),
        None => text,
    }
}

/// Every environment variable name the shipped server and core read.
///
/// Two rules, because the code states a name in two shapes:
///
/// * any `"KUMBUKUMBU_…"` literal, wherever it is written — in an `env::var`
///   call, in a `const … : &str`, or passed to a helper. This is the shape of
///   every variable this product owns, and catching the bare literal is what
///   survives the indirection that defeated the hand-audit.
/// * any literal inside `env::var("…")` that is spelled like an environment
///   variable. This picks up the names we do not own: `PORT`, `BIND_HOST`,
///   `QDRANT_API_KEY`, `ORT_DYLIB_PATH`.
fn variables_the_code_reads() -> BTreeSet<String> {
    let root = repo_root().join("rust");
    let mut files = Vec::new();
    rust_files(&root.join("server/src"), &mut files);
    rust_files(&root.join("core/src"), &mut files);
    assert!(
        files.len() > 10,
        "expected the server and core sources, found {} file(s) — has the tree moved?",
        files.len()
    );

    let mut found = BTreeSet::new();
    for path in &files {
        let code = shipped_code(path);
        for literal in string_literals(&code) {
            if SELECTION_PREFIXES.contains(&literal.as_str()) {
                for suffix in kumbukumbu_rag_core::Selection::VARIABLES {
                    found.insert(format!("{literal}_{suffix}"));
                }
            } else if literal.starts_with("KUMBUKUMBU_") && is_env_name(&literal) {
                found.insert(literal);
            }
        }
        for literal in literals_passed_to(&code, "env::var(") {
            if is_env_name(&literal) {
                found.insert(literal);
            }
        }
    }
    found
}

/// `SCREAMING_SNAKE_CASE`, at least four characters — the shape of a variable
/// name, which excludes the enum variants and short markers that share the
/// uppercase convention.
fn is_env_name(s: &str) -> bool {
    s.len() >= 4
        && s.starts_with(|c: char| c.is_ascii_uppercase())
        && s.chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

/// Double-quoted literals, skipping escapes so a `\"` inside one does not end
/// it early.
fn string_literals(code: &str) -> Vec<String> {
    let bytes: Vec<char> = code.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == '"' {
            let mut j = i + 1;
            let mut value = String::new();
            while j < bytes.len() && bytes[j] != '"' {
                if bytes[j] == '\\' {
                    j += 2;
                    continue;
                }
                value.push(bytes[j]);
                j += 1;
            }
            out.push(value);
            i = j + 1;
        } else {
            i += 1;
        }
    }
    out
}

/// The literal immediately following each occurrence of `opener`, when the
/// argument is a literal rather than a variable.
fn literals_passed_to(code: &str, opener: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (at, _) in code.match_indices(opener) {
        let rest = &code[at + opener.len()..];
        if !rest.starts_with('"') {
            continue; // `env::var(NAME)` — the const's own literal is caught above
        }
        if let Some(end) = rest[1..].find('"') {
            out.push(rest[1..1 + end].to_string());
        }
    }
    out
}

fn guide() -> String {
    let path = repo_root().join("docs/DEPLOYMENT-GUIDE.md");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The variables the guide's tables list, taken from the rows of the
/// "Environment Variables" section only.
fn variables_the_guide_lists(text: &str) -> BTreeSet<String> {
    let section = text
        .split_once("#### Environment Variables")
        .expect("the guide has an Environment Variables section")
        .1;
    let section = section
        .split_once("#### System Limits")
        .expect("that section is followed by System Limits")
        .0;

    section
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let rest = line.strip_prefix("| `")?;
            let name = rest.split('`').next()?;
            is_env_name(name).then(|| name.to_string())
        })
        .collect()
}

#[test]
fn every_variable_the_server_reads_is_in_the_deployment_guide() {
    let text = guide();
    let listed = variables_the_guide_lists(&text);

    let missing: Vec<_> = variables_the_code_reads()
        .into_iter()
        .filter(|name| !listed.contains(name))
        .collect();

    assert!(
        missing.is_empty(),
        "docs/DEPLOYMENT-GUIDE.md claims to list every variable the server \
         binary reads, and these are read but not in any of its tables:\n  {}\n\
         Add a row for each, saying what it does, its default, and — if it lets \
         the server start in a state it would otherwise refuse — what accepting \
         that state costs. A variable only in the source cannot be found by the \
         person deploying this.",
        missing.join("\n  ")
    );
}

#[test]
fn every_variable_the_guide_lists_is_one_the_server_reads() {
    let text = guide();
    let read = variables_the_code_reads();
    let exempt: BTreeSet<&str> = READ_ELSEWHERE.iter().map(|(name, _)| *name).collect();

    let phantom: Vec<_> = variables_the_guide_lists(&text)
        .into_iter()
        .filter(|name| !read.contains(name) && !exempt.contains(name.as_str()))
        .collect();

    assert!(
        phantom.is_empty(),
        "docs/DEPLOYMENT-GUIDE.md lists these, and nothing in the server or core \
         reads them:\n  {}\n\
         Setting one of these does nothing, which is worse than it being absent: \
         an operator sets it, believes it took effect, and tunes the wrong thing. \
         Remove the row, or add it to READ_ELSEWHERE in this test with the reason \
         the scan cannot see it.",
        phantom.join("\n  ")
    );
}

#[test]
fn the_three_refusals_name_their_own_way_out() {
    // Each of these is the ONLY way to start a server that is refusing to
    // start. The refusal message has to name it, or the operator is left
    // reading source at the worst possible moment.
    //
    // This looks INSIDE each `panic!` argument list, not near one. The first
    // version of this test asked whether a `panic!` appeared within a thousand
    // characters, and it stayed green when the name was deleted from the
    // refusal that needed it — a neighbouring panic answered for it. A check
    // that matches on something it does not control is the defect it exists to
    // catch.
    //
    // A refusal may name the variable through the `const` that holds it, which
    // is what `KUMBUKUMBU_RAG_EMBEDDING_REBASELINE` does. The rendered message
    // is the same, so both spellings count.
    let main = shipped_code(&repo_root().join("rust/server/src/main.rs"));
    let refusals = panic_arguments(&main);
    assert!(
        refusals.len() > 3,
        "expected several refusals in the server's startup path, found {}",
        refusals.len()
    );

    for switch in [
        "KUMBUKUMBU_RAG_ALLOW_INMEMORY_STORE",
        "KUMBUKUMBU_RAG_ALLOW_PARTIAL_HYDRATION",
        "KUMBUKUMBU_RAG_EMBEDDING_REBASELINE",
    ] {
        let mut spellings = vec![switch.to_string()];
        spellings.extend(const_names_holding(&main, switch));

        let named = refusals
            .iter()
            .any(|refusal| spellings.iter().any(|s| refusal.contains(s.as_str())));

        assert!(
            named,
            "{switch} lets the server start in a state it otherwise refuses, and no \
             panic! in the server names it — neither directly nor through a const \
             holding it. An operator who hits that refusal reads the message, not \
             this repository."
        );
    }
}

/// The argument text of every `panic!(…)` in `code`.
///
/// Parens are counted to the matching close, skipping any inside a string
/// literal so a `")"` in a message does not end the call early.
fn panic_arguments(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (at, _) in code.match_indices("panic!(") {
        let body: Vec<char> = code[at + "panic!(".len()..].chars().collect();
        let mut depth = 1usize;
        let mut in_string = false;
        let mut text = String::new();
        let mut i = 0;
        while i < body.len() {
            let c = body[i];
            if in_string {
                if c == '\\' {
                    i += 2;
                    continue;
                }
                if c == '"' {
                    in_string = false;
                }
            } else {
                match c {
                    '"' => in_string = true,
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            text.push(c);
            i += 1;
        }
        out.push(text);
    }
    out
}

/// The identifiers of any `const … : &str = "<value>"` holding `value`.
fn const_names_holding(code: &str, value: &str) -> Vec<String> {
    let needle = format!("= \"{value}\"");
    code.match_indices(&needle)
        .filter_map(|(at, _)| {
            let decl = code[..at].rsplit_once("const ")?.1;
            let name = decl.split(':').next()?.trim();
            (!name.is_empty() && !name.contains(char::is_whitespace)).then(|| name.to_string())
        })
        .collect()
}
