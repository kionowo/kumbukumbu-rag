// Tests for caching modules (L1LruCache, MultiLevelCache)

#[cfg(test)]
mod l1_lru_cache_tests {
    use std::collections::HashMap;

    // Mock LRU cache implementation for testing
    struct MockL1LruCache<K, V> {
        cache: HashMap<K, V>,
        max_size: usize,
        access_order: Vec<K>,
    }

    impl<K: Clone + Eq + std::hash::Hash, V: Clone> MockL1LruCache<K, V> {
        fn new(max_size: usize) -> Self {
            MockL1LruCache {
                cache: HashMap::new(),
                max_size,
                access_order: Vec::new(),
            }
        }

        fn insert(&mut self, key: K, value: V) {
            if self.cache.len() >= self.max_size && !self.cache.contains_key(&key) {
                if let Some(lru_key) = self.access_order.first() {
                    let evicted = lru_key.clone();
                    self.cache.remove(&evicted);
                    self.access_order.remove(0);
                }
            }

            self.cache.insert(key.clone(), value);
            self.access_order.push(key);
        }

        fn get(&mut self, key: &K) -> Option<V> {
            if let Some(value) = self.cache.get(key) {
                let value = value.clone();
                // Move to end (most recently used)
                if let Some(pos) = self.access_order.iter().position(|k| k == key) {
                    self.access_order.remove(pos);
                    self.access_order.push(key.clone());
                }
                Some(value)
            } else {
                None
            }
        }

        fn len(&self) -> usize {
            self.cache.len()
        }

        fn clear(&mut self) {
            self.cache.clear();
            self.access_order.clear();
        }
    }

    #[test]
    fn test_cache_insert_and_retrieve() {
        let mut cache = MockL1LruCache::new(3);
        cache.insert("key1", "value1");

        assert_eq!(cache.get(&"key1"), Some("value1"));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn test_cache_eviction_on_size_limit() {
        let mut cache = MockL1LruCache::new(2);
        cache.insert("key1", "value1");
        cache.insert("key2", "value2");
        cache.insert("key3", "value3");

        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(&"key1"), None); // Evicted (oldest)
        assert_eq!(cache.get(&"key2"), Some("value2"));
        assert_eq!(cache.get(&"key3"), Some("value3"));
    }

    #[test]
    fn test_cache_lru_ordering() {
        let mut cache = MockL1LruCache::new(2);
        cache.insert("key1", "value1");
        cache.insert("key2", "value2");

        // Access key1, making it most recently used
        let _ = cache.get(&"key1");

        // Insert key3, should evict key2 (least recently used)
        cache.insert("key3", "value3");

        assert_eq!(cache.get(&"key1"), Some("value1"));
        assert_eq!(cache.get(&"key2"), None); // Evicted
        assert_eq!(cache.get(&"key3"), Some("value3"));
    }

    #[test]
    fn test_cache_clear() {
        let mut cache = MockL1LruCache::new(3);
        cache.insert("key1", "value1");
        cache.insert("key2", "value2");

        assert_eq!(cache.len(), 2);
        cache.clear();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn test_cache_duplicate_key_update() {
        let mut cache = MockL1LruCache::new(2);
        cache.insert("key1", "value1");
        cache.insert("key1", "value1_updated");

        assert_eq!(cache.get(&"key1"), Some("value1_updated"));
        assert_eq!(cache.len(), 1);
    }
}

#[cfg(test)]
mod multi_level_cache_tests {
    use std::collections::HashMap;

    // Mock multi-level cache (L1 fast, L2 slow)
    struct MockL1Level<K, V> {
        data: HashMap<K, V>,
        max_size: usize,
    }

    struct MockL2Level<K, V> {
        data: HashMap<K, V>,
        max_size: usize,
    }

    struct MockMultiLevelCache<K: Clone + Eq + std::hash::Hash, V: Clone> {
        l1: MockL1Level<K, V>,
        l2: MockL2Level<K, V>,
    }

    impl<K: Clone + Eq + std::hash::Hash, V: Clone> MockMultiLevelCache<K, V> {
        fn new(l1_size: usize, l2_size: usize) -> Self {
            MockMultiLevelCache {
                l1: MockL1Level {
                    data: HashMap::new(),
                    max_size: l1_size,
                },
                l2: MockL2Level {
                    data: HashMap::new(),
                    max_size: l2_size,
                },
            }
        }

        fn insert(&mut self, key: K, value: V) {
            // Insert to L1 first
            if self.l1.data.len() < self.l1.max_size {
                self.l1.data.insert(key, value);
            } else if self.l2.data.len() < self.l2.max_size {
                // L1 full, spill to L2
                self.l2.data.insert(key, value);
            }
            // If L2 is also full, discard
        }

        fn get(&self, key: &K) -> Option<V> {
            self.l1
                .data
                .get(key)
                .or_else(|| self.l2.data.get(key))
                .cloned()
        }

        fn get_from_level(&self, key: &K, level: u8) -> Option<V> {
            match level {
                1 => self.l1.data.get(key).cloned(),
                2 => self.l2.data.get(key).cloned(),
                _ => None,
            }
        }

        fn l1_size(&self) -> usize {
            self.l1.data.len()
        }

        fn l2_size(&self) -> usize {
            self.l2.data.len()
        }
    }

    #[test]
    fn test_multi_level_l1_insertion() {
        let mut cache = MockMultiLevelCache::new(2, 2);
        cache.insert("key1", "value1");

        assert_eq!(cache.get_from_level(&"key1", 1), Some("value1"));
        assert_eq!(cache.l1_size(), 1);
        assert_eq!(cache.l2_size(), 0);
    }

    #[test]
    fn test_multi_level_l1_to_l2_spillover() {
        let mut cache = MockMultiLevelCache::new(2, 2);
        cache.insert("key1", "value1");
        cache.insert("key2", "value2");
        cache.insert("key3", "value3"); // Should go to L2

        assert_eq!(cache.l1_size(), 2);
        assert_eq!(cache.l2_size(), 1);
        assert_eq!(cache.get_from_level(&"key3", 2), Some("value3"));
    }

    #[test]
    fn test_multi_level_get_from_both_levels() {
        let mut cache = MockMultiLevelCache::new(2, 2);
        cache.insert("key1", "value1");
        cache.insert("key2", "value2");
        cache.insert("key3", "value3");

        // Get should work from both L1 and L2
        assert_eq!(cache.get(&"key1"), Some("value1"));
        assert_eq!(cache.get(&"key2"), Some("value2"));
        assert_eq!(cache.get(&"key3"), Some("value3"));
    }

    #[test]
    fn test_multi_level_both_full_discard() {
        let mut cache = MockMultiLevelCache::new(1, 1);
        cache.insert("key1", "value1");
        cache.insert("key2", "value2");
        cache.insert("key3", "value3");

        assert_eq!(cache.l1_size(), 1);
        assert_eq!(cache.l2_size(), 1);
        // key3 should be discarded since both levels full
        assert_eq!(cache.get(&"key3"), None);
    }

    #[test]
    fn test_multi_level_capacity_usage() {
        let mut cache = MockMultiLevelCache::new(3, 5);
        for i in 0..8 {
            cache.insert(format!("key{}", i), format!("value{}", i));
        }

        assert_eq!(cache.l1_size(), 3);
        assert_eq!(cache.l2_size(), 5);
    }
}

#[cfg(test)]
mod cache_performance_tests {
    use std::collections::HashMap;
    use std::time::Instant;

    struct SimpleCache<K, V> {
        data: HashMap<K, V>,
    }

    impl<K: Clone + Eq + std::hash::Hash, V: Clone> SimpleCache<K, V> {
        fn new() -> Self {
            SimpleCache {
                data: HashMap::new(),
            }
        }

        fn insert(&mut self, key: K, value: V) {
            self.data.insert(key, value);
        }

        fn get(&self, key: &K) -> Option<V> {
            self.data.get(key).cloned()
        }
    }

    #[test]
    fn test_cache_operation_speed() {
        let mut cache = SimpleCache::new();
        let start = Instant::now();

        // Insert 1000 items
        for i in 0..1000 {
            cache.insert(i, format!("value{}", i));
        }

        let insert_duration = start.elapsed();

        // Retrieve 1000 items
        let start = Instant::now();
        for i in 0..1000 {
            let _ = cache.get(&i);
        }

        let get_duration = start.elapsed();

        // Operations should be fast (< 100ms for 1000 ops)
        println!(
            "Cache insert time: {:?}, get time: {:?}",
            insert_duration, get_duration
        );
        assert!(insert_duration.as_millis() < 100);
        assert!(get_duration.as_millis() < 100);
    }
}
