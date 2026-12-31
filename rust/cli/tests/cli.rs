//! `search -f json` is read by a program: stdout holds the JSON and nothing else.

use std::process::{Command, Output};

fn run(store: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_kumbukumbu-rag"))
        .arg("--store-path")
        .arg(store)
        .args(args)
        .output()
        .expect("the binary runs")
}

#[test]
fn json_output_is_only_json_with_the_whole_text() {
    let dir = std::env::temp_dir().join(format!("kumbukumbu-rag-json-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text = "Bread needs flour, water and salt. ".repeat(5);
    let file = dir.join("bread.txt");
    std::fs::write(&file, &text).unwrap();
    let store = dir.join("store");

    let ingest = run(&store, &["ingest", file.to_str().unwrap()]);
    assert!(ingest.status.success(), "{ingest:?}");

    let found = run(&store, &["search", "bread", "-f", "json"]);
    assert!(found.status.success(), "{found:?}");
    let results: serde_json::Value = serde_json::from_slice(&found.stdout).expect("only JSON");
    let first = results[0]["text"].as_str().unwrap();
    assert!(first.len() > 100, "truncated: {first}");

    assert!(!run(&store, &["search", "bread", "-f", "xml"])
        .status
        .success());
    std::fs::remove_dir_all(&dir).unwrap();
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("kumbukumbu-rag-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn search(store: &std::path::Path, query: &str) -> Vec<serde_json::Value> {
    let found = run(store, &["search", query, "-f", "json"]);
    assert!(found.status.success(), "{found:?}");
    serde_json::from_slice(&found.stdout).expect("only JSON")
}

#[test]
fn the_best_result_is_the_text_that_answers() {
    // The vectors were a hash of the whole text: any query found any document.
    let dir = scratch("relevance");
    let docs = dir.join("docs");
    std::fs::create_dir_all(&docs).unwrap();
    for (name, text) in [
        ("bread", "Bread needs flour, water and salt."),
        ("rust", "Rust has no garbage collector."),
        ("paris", "Paris is the capital of France."),
    ] {
        std::fs::write(docs.join(format!("{name}.txt")), text).unwrap();
    }
    let store = dir.join("store");
    assert!(run(&store, &["ingest", docs.to_str().unwrap()])
        .status
        .success());
    for (query, answer) in [
        ("flour", "Bread"),
        ("garbage collector", "Rust"),
        ("capital", "Paris"),
    ] {
        let first = search(&store, query)[0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(first.starts_with(answer), "{query}: {first}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_ingested_again_replaces_itself_with_the_sizes_asked_for() {
    let dir = scratch("again");
    let file = dir.join("doc.txt");
    let store = dir.join("store");
    let path = file.to_str().unwrap();
    std::fs::write(&file, "old secret ".repeat(20)).unwrap();
    assert!(run(&store, &["ingest", path]).status.success());
    std::fs::write(&file, "new words here ".repeat(20)).unwrap();
    let again = run(&store, &["ingest", path, "-c", "40", "-o", "0"]);
    assert!(again.status.success());

    let results = search(&store, "secret");
    assert!(!results.is_empty());
    for r in &results {
        let text = r["text"].as_str().unwrap();
        assert!(!text.contains("secret"), "{text}");
        assert!(text.len() <= 40, "{text}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_that_is_not_text_does_not_lose_the_others() {
    let dir = scratch("skipped");
    let docs = dir.join("docs");
    std::fs::create_dir_all(&docs).unwrap();
    std::fs::write(docs.join("a.txt"), [0xff, 0xfe, 0x00]).unwrap();
    std::fs::write(docs.join("b.txt"), "Bread needs flour.").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&docs, docs.join("loop")).unwrap();
    let store = dir.join("store");
    let ingest = run(&store, &["ingest", docs.to_str().unwrap(), "-r"]);
    assert!(!ingest.status.success(), "the failure is said");
    assert_eq!(search(&store, "bread").len(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_store_of_another_embedder_is_refused_and_an_old_one_is_converted() {
    let dir = scratch("stores");
    let store = dir.join("store");
    std::fs::create_dir_all(&store).unwrap();
    let file = store.join("kumbukumbu_store.json");
    let old = |id: u32, text: &str| serde_json::json!({"id": id, "vector": vec![0.5; 768], "metadata": {"doc_id": text, "text": text}});
    let mut snapshot = serde_json::json!({
        "dimension": 768, "next_id": 3,
        "entries": [old(1, "Rust has no garbage collector."), old(2, "Bread needs flour.")],
    });
    std::fs::write(&file, snapshot.to_string()).unwrap();
    assert_eq!(search(&store, "flour")[0]["text"], "Bread needs flour.");

    snapshot["embedder"] = "another-model/768".into();
    std::fs::write(&file, snapshot.to_string()).unwrap();
    let refused = run(&store, &["search", "flour"]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("another-model"));

    std::fs::write(&file, "{").unwrap();
    let refused = run(&store, &["search", "flour"]);
    assert_eq!(refused.status.code(), Some(1), "{refused:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}
