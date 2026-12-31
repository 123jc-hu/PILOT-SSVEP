"""Compare a Benchmark cache's class-indexed frequency and phase vectors to a local SSTIM table."""

import argparse
from pathlib import Path

import numpy as np
from rdflib import Graph, Namespace

EX = Namespace("https://w3id.org/sstim/exposure#")
TARGET = Namespace(
    "https://w3id.org/sstim/implementation/bsclab/protocol/wang-2017-ssvep-40-target-speller#"
)


def check(cache, reference):
    with np.load(cache, allow_pickle=False) as data:
        freqs, phases = data["freqs"], data["phases"]
    for name, vector in (("freqs", freqs), ("phases", phases)):
        if vector.shape != (40,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all():
            raise ValueError(f"{name} must be a finite numeric vector of length 40")

    # Unlike a sorted grid, target-01 through target-40 follow the cache's class axis.
    graph = Graph().parse(data=Path(reference).read_bytes(), format="turtle")
    for i, (hz, radians) in enumerate(zip(freqs, phases)):
        target = TARGET[f"target-{i + 1:02d}"]
        rates = list(graph.objects(target, EX.hasFlickerRateHz))
        starts = list(graph.objects(target, EX.hasInitialPhase))
        if len(rates) != 1 or len(starts) != 1:
            raise ValueError(f"class {i} needs one frequency and one phase in the reference")
        expected_hz, expected_cycles = float(rates[0]), float(starts[0])
        if not (0 < expected_hz < np.inf and 0 <= expected_cycles < 1):
            raise ValueError(f"invalid reference values for class {i}")
        cycles = float(radians) / (2 * np.pi) % 1
        # Shortest distance around the phase circle, in cycles.
        distance = abs((cycles - expected_cycles + 0.5) % 1 - 0.5)
        if abs(float(hz) - expected_hz) > 1e-6 or distance > 1e-6:
            raise ValueError(
                f"class {i} (target-{i + 1:02d}) has {hz:.10g} Hz, {cycles:.10g} cycles, "
                f"expected {expected_hz:g} Hz, {expected_cycles:g} cycles"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="benchmark_tw...npz")
    parser.add_argument("reference", type=Path, help="local Wang 2017 SSTIM Turtle file")
    args = parser.parse_args()
    try:
        check(args.cache, args.reference)
    except (OSError, KeyError, ValueError, SyntaxError) as error:
        parser.error(str(error))
    print("All 40 Benchmark frequency and phase pairs match in class order.")
