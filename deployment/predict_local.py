"""Local inference demo for the frozen DeepCSAT research release."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases" / "DeepCSAT_Experiment_A_Frozen_20261223"


class CSATAnn(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.30),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 5),
        )

    def forward(self, x):
        return self.network(x)


def forward_with_trace(model, inputs):
    """Run the same CPU layers and collect timings and sampled activations."""
    stages = []

    def sample(name, tensor, elapsed_ms):
        row = tensor[0].detach().cpu().numpy()
        # Show the largest magnitudes so sparse encoded inputs remain visible.
        indices = np.argsort(-np.abs(row), kind="stable")[:min(12, len(row))]
        indices.sort()
        stages.append({
            "name": name, "width": len(row), "ms": elapsed_ms,
            "nodes": [{"index": int(i), "value": float(row[i])} for i in indices],
        })

    sample("Encoded input", inputs, 0)
    x = inputs
    for name, start, end in [
        ("Hidden layer 1", 0, 4),
        ("Hidden layer 2", 4, 8),
        ("Hidden layer 3", 8, 11),
        ("Output logits", 11, 12),
    ]:
        started = time.perf_counter_ns()
        for index in range(start, end):
            x = model.network[index](x)
        elapsed = (time.perf_counter_ns() - started) / 1_000_000
        sample(name, x, elapsed)
    started = time.perf_counter_ns()
    scores = x.softmax(dim=1)
    sample("Softmax scores", scores, (time.perf_counter_ns() - started) / 1_000_000)
    return scores, stages


def predict(records, on_step=None, on_trace=None):
    def completed(step):
        if on_step is not None:
            on_step(step)

    metadata = json.loads((RELEASE / "reports/experiment_metadata.json").read_text())
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError("Input must be an object or a nonempty list of objects")
    frame = pd.DataFrame(records)
    for column, period, prefix in [
        ("issue_hour", 24, "issue_hour"), ("issue_day_of_week", 7, "issue_dow")
    ]:
        if column not in frame:
            raise ValueError(f"Missing input: {column}")
        values = pd.to_numeric(frame[column], errors="raise")
        if values.isna().any() or not values.between(0, period - 1).all():
            raise ValueError(f"Invalid values for {column}")
        frame[prefix + "_sin"] = np.sin(2 * np.pi * values / period)
        frame[prefix + "_cos"] = np.cos(2 * np.pi * values / period)
    features = metadata["categorical_features"] + metadata["numerical_features"]
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing features: {missing}")
    completed("Input validation")
    # Only load the locally supplied, trusted release artifacts.
    preprocessor = joblib.load(RELEASE / "model/preprocessor.joblib")
    x = preprocessor.transform(frame[features])
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] != metadata["input_dimensions"] or not np.isfinite(x).all():
        raise ValueError("Invalid transformed inputs")
    completed("Frozen preprocessing")
    model = CSATAnn(metadata["input_dimensions"])
    model.load_state_dict(torch.load(RELEASE / "model/best_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    completed("ANN model loading")
    with torch.inference_mode():
        inputs = torch.from_numpy(x)
        if on_trace is None:
            scores = model(inputs).softmax(dim=1).numpy()
        else:
            scores, stages = forward_with_trace(model, inputs)
            scores = scores.numpy()
            on_trace(stages)
    completed("Prediction")
    return [
        {"predicted_csat": int(row.argmax()) + 1, "class_scores": row.tolist()}
        for row in scores
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("example.json"))
    args = parser.parse_args()
    print(json.dumps(predict(json.loads(args.input.read_text(encoding="utf-8"))), indent=2))


if __name__ == "__main__":
    main()
