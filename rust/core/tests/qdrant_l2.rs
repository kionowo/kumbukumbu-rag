//! `KUMBUKUMBU_RAG_QDRANT_URL=http://127.0.0.1:6334 cargo test --test qdrant_l2 -- --ignored`

use kumbukumbu_rag_core::{QdrantVectorStore, QdrantVectorStoreConfig, VectorStore};

#[tokio::test]
#[ignore = "needs Qdrant"]
async fn qdrant_gives_the_nearest_first_with_l2() {
    let url = std::env::var("KUMBUKUMBU_RAG_QDRANT_URL").expect("KUMBUKUMBU_RAG_QDRANT_URL");
    let name = format!("l2_{}", std::process::id());
    let config = QdrantVectorStoreConfig::new(url, name, 2).with_metric("l2");
    let store = QdrantVectorStore::new(config).await.unwrap();
    store.clear().await.unwrap();
    for (id, x) in [(1, 5.0), (2, 1.0), (3, 3.0)] {
        store.upsert(id, vec![x, 0.0], None).await.unwrap();
    }
    let found = store
        .search_with_threshold(&[1.0, 0.0], 3, Some(-2.5))
        .await
        .unwrap();
    assert_eq!(found.iter().map(|r| r.id).collect::<Vec<_>>(), [2, 3]);
    assert_eq!(found[1].score, -2.0);
    store.clear().await.unwrap();
}
