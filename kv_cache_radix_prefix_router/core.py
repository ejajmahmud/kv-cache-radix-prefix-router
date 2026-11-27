"""Compressed Radix-tree KV-cache prefix router with load tie-breaking."""
import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union


@dataclass
class WorkerState:
    worker_id: str
    max_inflight: int = 16
    active_requests: int = 0
    total_routed: int = 0
    kv_hit_tokens: int = 0
    kv_total_tokens: int = 0

    @property
    def load_ratio(self) -> float:
        if self.max_inflight <= 0:
            return 1.0
        return self.active_requests / float(self.max_inflight)

    @property
    def available(self) -> bool:
        return self.active_requests < self.max_inflight


@dataclass
class RoutingDecision:
    worker_id: str
    matched_tokens: int
    total_tokens: int
    cache_hit_ratio: float
    reason: str


class _RadixNode:
    def __init__(self, segment: Tuple[int, ...] = ()) -> None:
        self.segment: Tuple[int, ...] = segment
        self.children: Dict[int, "_RadixNode"] = {}
        self.replicas: Dict[str, float] = {}


def tokenize_prompt(prompt: str) -> Tuple[int, ...]:
    """Deterministic whitespace tokenizer mapping terms to stable 31-bit ints."""
    parts = prompt.strip().split()
    tokens: List[int] = []
    for part in parts:
        digest = hashlib.blake2b(part.encode("utf-8"), digest_size=4).digest()
        tokens.append(int.from_bytes(digest, "big") & 0x7FFFFFFF)
    return tuple(tokens)


class RadixPrefixRouter:
    """Routes LLM inference requests to replicas maximizing KV-cache prefix overlap."""

    def __init__(self, ttl_seconds: float = 300.0) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.ttl_seconds = ttl_seconds
        self._root = _RadixNode()
        self._workers: Dict[str, WorkerState] = {}

    def register_worker(self, worker_id: str, max_inflight: int = 16) -> WorkerState:
        if not worker_id or max_inflight <= 0:
            raise ValueError("worker_id must be non-empty and max_inflight > 0")
        state = WorkerState(worker_id=worker_id, max_inflight=max_inflight)
        self._workers[worker_id] = state
        return state

    def unregister_worker(self, worker_id: str) -> None:
        if worker_id not in self._workers:
            raise KeyError(f"Unknown worker: {worker_id}")
        del self._workers[worker_id]
        self._remove_worker_from_tree(self._root, worker_id)

    def _remove_worker_from_tree(self, node: _RadixNode, worker_id: str) -> None:
        node.replicas.pop(worker_id, None)
        for child in list(node.children.values()):
            self._remove_worker_from_tree(child, worker_id)
        self._prune_empty_children(node)

    def _prune_empty_children(self, node: _RadixNode) -> None:
        for key in list(node.children.keys()):
            child = node.children[key]
            if not child.children and not child.replicas:
                del node.children[key]

    def _coerce_tokens(self, prompt_or_tokens: Union[str, Sequence[int]]) -> Tuple[int, ...]:
        if isinstance(prompt_or_tokens, str):
            tokens = tokenize_prompt(prompt_or_tokens)
        else:
            tokens = tuple(int(t) for t in prompt_or_tokens)
        if not tokens:
            raise ValueError("Prompt or token sequence must not be empty")
        return tokens

    def _alive_workers(self, replicas: Dict[str, float], now: float) -> Set[str]:
        alive: Set[str] = set()
        expired: List[str] = []
        for wid, seen_at in replicas.items():
            if (now - seen_at) > self.ttl_seconds or wid not in self._workers:
                expired.append(wid)
            else:
                alive.add(wid)
        for wid in expired:
            del replicas[wid]
        return alive

    def longest_prefix_match(
        self, tokens: Sequence[int], now: Optional[float] = None
    ) -> Tuple[int, Set[str]]:
        ts = time.time() if now is None else now
        node = self._root
        idx = 0
        best_depth = 0
        best_workers: Set[str] = set()
        n = len(tokens)

        while idx < n:
            child = node.children.get(tokens[idx])
            if child is None:
                break
            seg = child.segment
            matched_in_seg = 0
            while matched_in_seg < len(seg) and (idx + matched_in_seg) < n:
                if seg[matched_in_seg] != tokens[idx + matched_in_seg]:
                    break
                matched_in_seg += 1
            if matched_in_seg == 0:
                break
            idx += matched_in_seg
            alive = self._alive_workers(child.replicas, ts)
            if alive:
                best_depth = idx
                best_workers = alive
            if matched_in_seg < len(seg):
                break
            node = child
        return best_depth, best_workers

    def _insert_prefix(self, tokens: Tuple[int, ...], worker_id: str, now: float) -> None:
        node = self._root
        idx = 0
        n = len(tokens)
        while idx < n:
            first = tokens[idx]
            child = node.children.get(first)
            if child is None:
                leaf = _RadixNode(segment=tokens[idx:])
                leaf.replicas[worker_id] = now
                node.children[first] = leaf
                return

            seg = child.segment
            common = 0
            while common < len(seg) and (idx + common) < n and seg[common] == tokens[idx + common]:
                common += 1

            if common == len(seg):
                child.replicas[worker_id] = now
                node = child
                idx += common
            else:
                split_node = _RadixNode(segment=seg[:common])
                split_node.replicas = dict(child.replicas)
                split_node.replicas[worker_id] = now

                child.segment = seg[common:]
                split_node.children[child.segment[0]] = child
                node.children[first] = split_node

                remainder = tokens[idx + common :]
                if remainder:
                    new_leaf = _RadixNode(segment=remainder)
                    new_leaf.replicas[worker_id] = now
                    split_node.children[remainder[0]] = new_leaf
                return

    def _pick_least_loaded(self, candidate_ids: Sequence[str]) -> Optional[WorkerState]:
        available = [self._workers[w] for w in candidate_ids if w in self._workers and self._workers[w].available]
        if not available:
            return None
        available.sort(key=lambda w: (w.load_ratio, w.active_requests, w.total_routed, w.worker_id))
        return available[0]

    def route(
        self,
        prompt_or_tokens: Union[str, Sequence[int]],
        now: Optional[float] = None,
        record_prefix: bool = True,
    ) -> RoutingDecision:
        if not self._workers:
            raise RuntimeError("No inference workers registered")
        ts = time.time() if now is None else now
        tokens = self._coerce_tokens(prompt_or_tokens)

        matched_depth, matched_workers = self.longest_prefix_match(tokens, now=ts)
        chosen = self._pick_least_loaded(list(matched_workers)) if matched_workers else None
        reason = "prefix_cache_hit"

        if chosen is None:
            chosen = self._pick_least_loaded(list(self._workers.keys()))
            if chosen is None:
                raise RuntimeError("All registered workers are at max_inflight capacity")
            reason = "saturated_fallback" if matched_workers else "cold_least_loaded"
            effective_match = 0
        else:
            effective_match = matched_depth

        chosen.active_requests += 1
        chosen.total_routed += 1
        chosen.kv_hit_tokens += effective_match
        chosen.kv_total_tokens += len(tokens)

        if record_prefix:
            self._insert_prefix(tokens, chosen.worker_id, ts)

        ratio = effective_match / float(len(tokens))
        return RoutingDecision(
            worker_id=chosen.worker_id,
            matched_tokens=effective_match,
            total_tokens=len(tokens),
            cache_hit_ratio=round(ratio, 4),
            reason=reason,
        )

    def complete(self, worker_id: str) -> None:
        if worker_id not in self._workers:
            raise KeyError(f"Unknown worker: {worker_id}")
        worker = self._workers[worker_id]
        if worker.active_requests > 0:
            worker.active_requests -= 1

    def evict_stale(self, max_age_sec: Optional[float] = None, now: Optional[float] = None) -> int:
        ts = time.time() if now is None else now
        cutoff = self.ttl_seconds if max_age_sec is None else max_age_sec
        removed = 0

        def _walk(node: _RadixNode) -> None:
            nonlocal removed
            for wid in list(node.replicas.keys()):
                if (ts - node.replicas[wid]) > cutoff:
                    del node.replicas[wid]
                    removed += 1
            for child in list(node.children.values()):
                _walk(child)
            self._prune_empty_children(node)

        _walk(self._root)
        return removed

    def node_count(self) -> int:
        def _count(node: _RadixNode) -> int:
            return 1 + sum(_count(c) for c in node.children.values())

        return _count(self._root) - 1

    def stats(self) -> Dict[str, object]:
        total_toks = sum(w.kv_total_tokens for w in self._workers.values())
        hit_toks = sum(w.kv_hit_tokens for w in self._workers.values())
        return {
            "radix_nodes": self.node_count(),
            "overall_kv_hit_ratio": round(hit_toks / float(total_toks), 4) if total_toks else 0.0,
            "workers": {
                wid: {
                    "active_requests": w.active_requests,
                    "max_inflight": w.max_inflight,
                    "total_routed": w.total_routed,
                }
                for wid, w in sorted(self._workers.items())
            },
        }
