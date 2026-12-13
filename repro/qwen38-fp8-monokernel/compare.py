"""Score TokenSpeed AgentX results against InferenceX's SGLang run on the dashboard's
axes: P90 interactivity (1 / P90 full-response inter-token latency, tok/s/user) and token
throughput per GPU.

  python3 compare.py                      # the results recorded in results.json
  python3 compare.py RESULT.json [...]    # InferenceX result files of your own runs

A TokenSpeed point "matches or exceeds" SGLang when no SGLang point dominates it and its
throughput is at least SGLang's curve (linear between SGLang's points, ordered by
interactivity) at its interactivity. Past SGLang's most interactive point the curve has
no value, so any throughput counts.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import urllib.request

SGLANG_RUN = "https://inferencex.semianalysis.com/api/unofficial-run?runId=47747832097"
RECORDED = pathlib.Path(__file__).with_name("results.json")


def sglang_points(url: str) -> dict[int, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "tokenspeed-repro"})
    with urllib.request.urlopen(req, timeout=60) as r:
        rows = json.load(r)["benchmarks"]
    return {
        row["conc"]: {
            "x": 1 / row["metrics"]["p90_full_response_itl"],
            "y": row["metrics"]["tput_per_gpu"],
        }
        for row in rows
    }


def result_point(path: str) -> tuple[int, dict]:
    d = json.load(open(path))
    rm = d["request_metrics"]
    return d["conc"], {
        "x": 1 / rm["latency"]["full_response_itl"]["p90"],
        "y": rm["throughput"]["per_gpu"]["total_tput_tps"] / d["num_gpus"],
    }


def recorded_points() -> list[tuple[int, dict]]:
    points = json.load(open(RECORDED))["tokenspeed"]["points"]
    return [
        (p["conc"], {"x": p["p90_interactivity_tok_s_user"], "y": p["tput_per_gpu_tok_s"]})
        for p in points
    ]


def curve_at(sg: dict[int, dict], x: float) -> float | None:
    pts = sorted((p["x"], p["y"]) for p in sg.values())
    if x > pts[-1][0]:
        return None
    if x <= pts[0][0]:
        return max(y for _, y in pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="*", help="InferenceX result JSON files")
    p.add_argument("--sglang", default=SGLANG_RUN, help="InferenceX run API URL")
    args = p.parse_args()
    sg = sglang_points(args.sglang)
    points = [result_point(f) for f in args.results] if args.results else recorded_points()
    for conc, pt in sorted(points, key=lambda cp: cp[0]):
        line = f"c{conc}: TokenSpeed {pt['x']:6.1f} tok/s/user, {pt['y']:8,.0f} tok/s/GPU"
        s = sg.get(conc)
        if s:
            line += (
                f" | SGLang {s['x']:6.1f}, {s['y']:8,.0f}"
                f" | interactivity {100 * (pt['x'] / s['x'] - 1):+.1f}%,"
                f" throughput {100 * (pt['y'] / s['y'] - 1):+.1f}%"
            )
        dominated = any(q["x"] >= pt["x"] and q["y"] >= pt["y"] for q in sg.values())
        cy = curve_at(sg, pt["x"])
        line += f" | on or above SGLang's curve: {not dominated and (cy is None or pt['y'] >= cy)}"
        print(line)


if __name__ == "__main__":
    main()
