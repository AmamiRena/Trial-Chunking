"""Time and memory it takes to find similar topics, for documents of 100, 1,000 and 10,000 topics.

    .venv/bin/python benchmarks/similarity.py
    .venv/bin/python benchmarks/similarity.py --dimension 3072 --topics 10000

Each line is a process of its own, so nothing is left over from the one before. The definition, which has a table and a
list of all pairs, is only measured up to 2,000 topics, and has to give the same links. The vectors are made up: groups of
about eight topics on one subject. Nothing is written to the disk.

Results of 23 December 2026 on two cores of an Intel Mac, with the memory needed besides the vectors:

    topics    dimension      tiles               definition
       100          384      0.0 s,   0 MB       0.0 s,   1 MB
     1,000          384      0.1 s,  12 MB       0.6 s,  93 MB
     1,000        3,072      0.1 s,   9 MB       0.6 s,  91 MB
    10,000          384      5.0 s,  64 MB       -
    10,000        3,072      8.5 s,  47 MB       -
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time

import numpy as np

from doc2topics.relate.neighbors import by_definition, nearest_pairs

WAYS = {"tiles": nearest_pairs, "definition": by_definition}
LARGEST_TABLE = 2000


def peak_memory() -> float:
    """MB of this process so far."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)


def measure(way: str, topics: int, dimension: int) -> dict:
    rng = np.random.default_rng(topics)
    subject = rng.integers(0, max(topics // 8, 1), topics)
    vectors = rng.normal(size=(int(subject.max()) + 1, dimension))[subject]
    for lo in range(0, topics, 256):  # in place, as the most this takes must stay below what is measured
        vectors[lo : lo + 256] += 1.5 * rng.normal(size=vectors[lo : lo + 256].shape)
    vectors -= vectors.mean(axis=0)
    vectors /= np.sqrt(np.einsum("ij,ij->i", vectors, vectors))[:, None]
    linked = {(i, i - 1) for i in range(1, topics)} | {(i, i - i % 10) for i in range(topics) if i % 10}
    groups = np.arange(topics) - (np.arange(topics) % 25 == 1)  # now and then a section in two parts
    before, start = peak_memory(), time.perf_counter()
    found = WAYS[way](vectors, np.ones(topics, dtype=bool), groups, linked, 3, 90, 0.0)
    return {
        "seconds": time.perf_counter() - start, "before": before, "peak": peak_memory(), "links": len(found),
        "digest": hashlib.sha256(json.dumps(found).encode()).hexdigest(),
    }  # fmt: skip


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options.add_argument("--topics", type=int, nargs="*", default=[100, 1000, 10000])
    options.add_argument("--dimension", type=int, default=384, help="of the vectors: 384 for the usual local model, 3072 for a large one")
    options.add_argument("--one", choices=WAYS, help=argparse.SUPPRESS)  # what the processes are started with
    args = options.parse_args()
    if args.one:
        print(json.dumps(measure(args.one, args.topics[0], args.dimension)))
        return
    print(f"{'':12}{'topics':>8}{'dimension':>11}{'seconds':>9}{'MB before':>11}{'MB at most':>12}{'links':>8}")
    for topics in args.topics:
        digests = set()
        for way in WAYS if topics <= LARGEST_TABLE else ("tiles",):
            command = [sys.executable, __file__, "--one", way, "--topics", str(topics), "--dimension", str(args.dimension)]
            r = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
            digests.add(r["digest"])
            print(f"{way:12}{topics:>8}{args.dimension:>11}{r['seconds']:>9.2f}{r['before']:>11.0f}{r['peak']:>12.0f}{r['links']:>8}")
        if len(digests) > 1:
            raise SystemExit("the two don't give the same links")


if __name__ == "__main__":
    main()
