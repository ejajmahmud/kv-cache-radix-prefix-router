"""Tests for KV-Cache Radix Prefix Router."""
import unittest
from kv_cache_radix_prefix_router.core import RadixPrefixRouter


class TestRadixPrefixRouter(unittest.TestCase):
    def test_longest_prefix_match_and_edge_split(self):
        router = RadixPrefixRouter(ttl_seconds=120.0)
        router.register_worker("w1", max_inflight=4)
        router.register_worker("w2", max_inflight=4)

        d1 = router.route([10, 20, 30, 40, 50], now=100.0)
        router.complete(d1.worker_id)

        # Diverges at token 40 -> triggers radix mid-edge split
        d2 = router.route([10, 20, 30, 99], now=101.0)
        self.assertEqual(d2.worker_id, d1.worker_id)
        self.assertEqual(d2.matched_tokens, 3)
        self.assertEqual(d2.reason, "prefix_cache_hit")

        # Longer overlap with [10, 20, 30, 40, 50]
        router.complete(d2.worker_id)
        d3 = router.route([10, 20, 30, 40, 50, 60], now=102.0)
        self.assertEqual(d3.worker_id, d1.worker_id)
        self.assertEqual(d3.matched_tokens, 5)

    def test_load_tie_breaker_and_saturation_fallback(self):
        router = RadixPrefixRouter(ttl_seconds=120.0)
        router.register_worker("w1", max_inflight=1)
        router.register_worker("w2", max_inflight=2)

        d1 = router.route("shared system instructions alpha", now=10.0)
        self.assertEqual(d1.worker_id, "w1")
        # w1 is now saturated at max_inflight=1, must fail over to w2
        d2 = router.route("shared system instructions alpha beta", now=11.0)
        self.assertEqual(d2.worker_id, "w2")
        self.assertEqual(d2.reason, "saturated_fallback")

        # Release w1 and check both w1 (load 0/1) vs w2 (load 1/2) have prefix
        router.complete("w1")
        d3 = router.route("shared system instructions alpha", now=12.0)
        self.assertEqual(d3.worker_id, "w1")

    def test_stale_eviction_and_complete(self):
        router = RadixPrefixRouter(ttl_seconds=10.0)
        router.register_worker("w1", max_inflight=2)
        router.route([1, 2, 3], now=100.0)
        router.complete("w1")
        self.assertGreater(router.node_count(), 0)
        removed = router.evict_stale(max_age_sec=10.0, now=115.0)
        self.assertGreater(removed, 0)
        self.assertEqual(router.node_count(), 0)

    def test_error_paths(self):
        router = RadixPrefixRouter()
        with self.assertRaises(RuntimeError):
            router.route("hello")
        router.register_worker("w1", max_inflight=1)
        with self.assertRaises(ValueError):
            router.route("   ")
        router.route("hello")
        with self.assertRaises(RuntimeError):
            router.route("world")
        with self.assertRaises(KeyError):
            router.complete("missing-worker")
