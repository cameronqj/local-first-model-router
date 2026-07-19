#!/usr/bin/env python3
"""Train a prompt-redacted local k-NN embedding artifact from the dev split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from local_first_model_router.embedding import QUERY_PREFIX


def cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return -1.0
    return numerator / (left_norm * right_norm)


def embed(client: httpx.Client, base_url: str, model: str, prompt: str, timeout: float) -> list[float]:
    response = client.post(
        f"{base_url.rstrip('/')}/embeddings",
        json={"model": model, "input": f"{QUERY_PREFIX}{prompt}"},
        timeout=timeout,
    )
    response.raise_for_status()
    vector = response.json()["data"][0]["embedding"]
    if not isinstance(vector, list) or not vector or not all(isinstance(value, (int, float)) for value in vector):
        raise ValueError("embedding response did not contain a numeric vector")
    return [float(value) for value in vector]


def predict(
    examples: list[tuple[str, list[float]]],
    vector: list[float],
    *,
    exclude: Optional[int] = None,
    k: int = 7,
) -> tuple[str, float]:
    neighbors = sorted(
        (
            (cosine(vector, other), label, index)
            for index, (label, other) in enumerate(examples)
            if index != exclude
        ),
        reverse=True,
    )[: min(k, len(examples) - (1 if exclude is not None else 0))]
    votes: dict[str, float] = {}
    for score, label, _ in neighbors:
        votes[label] = votes.get(label, 0.0) + max(score, 0.0)
    label = max(votes, key=votes.get)
    per_label: dict[str, float] = {}
    for score, neighbor_label, _ in neighbors:
        per_label[neighbor_label] = max(per_label.get(neighbor_label, -1.0), score)
    ordered = sorted(per_label.values(), reverse=True)
    margin = ordered[0] - ordered[1] if len(ordered) > 1 else 0.0
    return label, max(0.0, margin)


def pav_calibration(points: list[tuple[float, bool]]) -> list[dict[str, float]]:
    """Fit a monotonic margin-to-accuracy calibration table without sklearn."""

    blocks: list[dict[str, float]] = []
    for margin, correct in sorted(points):
        blocks.append({"max_margin": margin, "probability": float(correct), "weight": 1.0})
        while len(blocks) >= 2 and blocks[-2]["probability"] > blocks[-1]["probability"]:
            right = blocks.pop()
            left = blocks.pop()
            weight = left["weight"] + right["weight"]
            blocks.append({
                "max_margin": right["max_margin"],
                "probability": (left["probability"] * left["weight"] + right["probability"] * right["weight"]) / weight,
                "weight": weight,
            })
    return [
        {"max_margin": round(block["max_margin"], 6), "probability": round(block["probability"], 6)}
        for block in blocks
    ]


def fingerprint(payload: dict[str, Any]) -> str:
    stable = {key: value for key, value in payload.items() if key not in {"generated_at", "fingerprint"}}
    rendered = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(rendered).hexdigest()}"


def run(base_url: str, model: str, cases_path: Path, output: Path, *, timeout: float, k: int) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    examples: list[tuple[str, list[float]]] = []
    with httpx.Client(timeout=timeout) as client:
        for case in cases:
            examples.append((str(case["expected_route_risk"]), embed(client, base_url, model, case["prompt"], timeout)))
    dimensions = {len(vector) for _, vector in examples}
    if len(dimensions) != 1:
        raise ValueError("embedding dimensions are inconsistent")
    calibration_points = []
    for index, (case, example) in enumerate(zip(cases, examples)):
        predicted, margin = predict(examples, example[1], exclude=index, k=k)
        calibration_points.append((margin, predicted == case["expected_route_risk"]))
    payload: dict[str, Any] = {
        "artifact_type": "embedding_knn",
        "schema_version": 1,
        "model": model,
        "k": k,
        "embedding_dimensions": next(iter(dimensions)),
        "fixture_split": "development",
        "fixture_case_count": len(cases),
        "label_counts": {label: sum(item[0] == label for item in examples) for label in sorted({item[0] for item in examples})},
        "prefix": QUERY_PREFIX,
        "calibration": pav_calibration(calibration_points),
        "examples": [{"label": label, "vector": vector} for label, vector in examples],
        "prompt_content_saved": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    payload["fingerprint"] = fingerprint(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "artifact_type": payload["artifact_type"],
        "schema_version": payload["schema_version"],
        "fixture_case_count": payload["fixture_case_count"],
        "embedding_dimensions": payload["embedding_dimensions"],
        "fingerprint": payload["fingerprint"],
        "calibration_points": len(calibration_points),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8803/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", type=Path, default=Path("eval/classifier_cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--k", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args.base_url, args.model, args.cases, args.output, timeout=args.timeout, k=args.k), indent=2))


if __name__ == "__main__":
    main()
