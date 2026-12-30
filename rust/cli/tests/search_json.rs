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
