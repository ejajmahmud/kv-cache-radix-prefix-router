"""CLI for KV-Cache Radix Prefix Router."""
import argparse
import json
from .core import RadixPrefixRouter


def main() -> None:
    parser = argparse.ArgumentParser(description="KV-Cache Radix Prefix Router CLI")
    parser.add_argument("--workers", type=int, default=2, help="Number of replicas")
    parser.add_argument("--max-inflight", type=int, default=4, help="Max inflight per worker")
    args = parser.parse_args()

    router = RadixPrefixRouter()
    for i in range(args.workers):
        router.register_worker(f"worker-{i}", max_inflight=args.max_inflight)

    d1 = router.route("system prompt: summarize diffs cleanly. file: app.py")
    router.complete(d1.worker_id)
    d2 = router.route("system prompt: summarize diffs cleanly. file: core.py")
    print(json.dumps({"first": d1.__dict__, "second": d2.__dict__, "stats": router.stats()}, indent=2))


if __name__ == "__main__":
    main()
