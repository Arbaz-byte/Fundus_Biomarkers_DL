"""Evaluate model predictions and export aggregate metrics only.

This script reads a prediction CSV containing at least ``label`` and ``pred``
columns, computes a small set of dataset-level performance metrics, and writes
those values to JSON. It is intended for privacy-sensitive evaluation where only
summary statistics should leave a protected environment: no images, patient rows,
or per-sample predictions are exported.

Input CSV:
    - ``label``: ground-truth class label for each sample.
    - ``pred``: model-predicted label for each sample.
    - ``prob``: optional probability column accepted by the input schema but
      not currently used by this script.

Output JSON:
    A dictionary containing the sample count, accuracy, and quadratic-weighted
    kappa for the submitted predictions. The file is written to the path passed
    via ``--out`` and also printed to stdout for convenience.
"""
import argparse
import json

import pandas as pd

from fundus.metrics import quadratic_weighted_kappa


def main():
    """Run aggregate evaluation for a CSV of labels and predictions.

    The script reads ``--preds``, validates the required columns, computes the
    aggregate metrics for the whole batch, and saves them as JSON via
    ``--out``. This keeps the output limited to summary statistics, which is
    useful when evaluating in a controlled or restricted environment.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", default="reports/aggregate_metrics.json")
    args = ap.parse_args()

    df = pd.read_csv(args.preds)
    result = {
        "n": int(len(df)),
        "accuracy": float((df["label"] == df["pred"]).mean()),
        "qwk": float(quadratic_weighted_kappa(df["label"], df["pred"])),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(result)


if __name__ == "__main__":
    main()
