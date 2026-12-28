import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = [
    ("CNN Baseline", "cnn"),
    ("LSTM Baseline", "lstm"),
    ("Proposed CNN-LSTM", "cnn_lstm"),
    ("Improved CNN-BiLSTM", "improved"),
]


def main():
    rows = []
    for label, model_id in MODELS:
        metrics_path = Path(f"results/{model_id}/metrics.json")
        config_path = Path(f"results/{model_id}/config.json")

        if not metrics_path.exists():
            print(f"[WARN] Missing {metrics_path} — skipping {label}.")
            continue

        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        if m.get("split") != "test" or m.get("n_samples") != 2947:
            print(f"[WARN] {metrics_path}: expected final test metrics (2947 samples). Skipping.")
            continue
        cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

        rows.append({
            "Model": label,
            "Split": m.get("split", "N/A"),
            "Accuracy": round(m.get("accuracy", 0.0), 4),
            "Precision Macro": round(m.get("precision_macro", 0.0), 4),
            "Recall Macro": round(m.get("recall_macro", 0.0), 4),
            "F1 Macro": round(m.get("f1_macro", 0.0), 4),
            "Total Params": cfg.get("total_params", cfg.get("trainable_parameters", "N/A")),
            "Train Time (s)": cfg.get("train_time_sec", cfg.get("runtime_seconds", "N/A")),
        })

    if not rows:
        print("[ERROR] No metrics.json files found.")
        return

    df = pd.DataFrame(rows)
    if len(df) != len(MODELS):
        print(f"[WARN] Comparison incomplete: {len(df)}/{len(MODELS)} models have valid final test metrics.")
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "comparison.csv"
    df.to_csv(out_csv, index=False)

    print(f"[SAVED] {out_csv}\n")
    print(df.to_string(index=False))

    # Grouped bar chart
    metric_cols = ["Accuracy", "Precision Macro", "Recall Macro", "F1 Macro"]
    x = np.arange(len(df))
    width = 0.2

    plt.figure(figsize=(10, 6))
    for i, col in enumerate(metric_cols):
        plt.bar(x + (i - 1.5) * width, df[col], width, label=col)

    plt.xticks(x, df["Model"], rotation=15, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("HAR Model Comparison (All Experiments)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison.png", dpi=150)
    plt.close()
    print("[SAVED] results/comparison.png")


if __name__ == "__main__":
    main()