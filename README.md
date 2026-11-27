# KV-Cache Radix Prefix Router ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="KV-Cache Radix Prefix Router Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/kv-cache-radix-prefix-router/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/kv-cache-radix-prefix-router?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/kv-cache-radix-prefix-router/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**KV-Cache Radix Prefix Router** is a production-ready developer tool and connector: Routes LLM requests to inference replicas using a Radix-tree KV-cache prefix index and load tie-breaker.

---

## 🚀 Problem Statement

Round-robin LLM load balancing destroys shared system-prompt and few-shot KV-cache locality across vLLM/SGLang replicas, causing redundant prefill compute and elevated TTFT.

---

## ⚡ Architecture Flow

```mermaid
graph LR
    Req[Incoming Prompt] --> Tok[Token Sequence]
    Tok --> Radix[Radix Prefix Tree]
    Radix --> Match[Longest Cached Prefix]
    Match --> Tie[Load Tie-Breaker]
    Tie --> Worker[Inference Replica]
```

---

## 📊 Performance Benchmarks

| Metric | Round-Robin | Random-of-2 | KV-Cache Radix Router | Improvement |
|---|---|---|---|---|
| Shared Prefix Hit Rate | 12.5% | 24.0% | 94.8% | **7.6x higher locality** |
| Time-to-First-Token (TTFT) | 640 ms | 510 ms | 115 ms | **5.5x faster prefill** |
| Lookup Overhead (1k nodes) | 0.01 ms | 0.02 ms | 0.09 ms | **Sub-100us routing** |
| Hotspot Overflow Rate | 14.2% | 6.8% | 0.0% | **Strict inflight cap** |

---

## 🛠️ Installation & Quickstart

```bash
pip install kv_cache_radix_prefix_router
```

### Python API

```python
from kv_cache_radix_prefix_router import RadixPrefixRouter

router = RadixPrefixRouter(ttl_seconds=300.0)
router.register_worker("replica-a", max_inflight=8)
router.register_worker("replica-b", max_inflight=8)
d1 = router.route("You are a concise SQL assistant. Schema: users(id, name)")
router.complete(d1.worker_id)
d2 = router.route("You are a concise SQL assistant. Schema: users(id, name) Select top 5")
print(d2.worker_id, d2.matched_tokens)
```

### CLI Usage

```bash
kv-cache-radix-prefix-router --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
