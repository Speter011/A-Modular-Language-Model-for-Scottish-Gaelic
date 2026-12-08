import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Results directory
results_dir_coarse = Path("../results/coarse")
results_dir_fine = Path("../results/fine")
results_dir_coarse.mkdir(parents=True, exist_ok=True)
results_dir_fine.mkdir(parents=True, exist_ok=True)

results = []


def plot_learning_curve(tagset, results_dir):

    results = []
    missing_sizes = []

    # Read evaluation results for training sizes 1–100%
    for size in range(1, 101):

        json_file = results_dir / f"{tagset}_{size}_evaluation_metrics.json"

        if not json_file.exists():
            missing_sizes.append(size)
            continue

        with open(json_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        accuracy = metrics["tag_acc"]

        results.append({
            "training_percentage": size,
            "accuracy": accuracy
        })

    # Check whether any results were found
    if not results:
        print(f"No evaluation results found for {tagset}.")
        return pd.DataFrame()

    # Convert results to DataFrame
    df = pd.DataFrame(results)

    # Sort by training percentage
    df = df.sort_values("training_percentage")

    # Report missing percentages
    if missing_sizes:
        print(f"\nMissing {tagset} results for:")
        print(missing_sizes)
    else:
        print(f"\nAll {tagset} results found.")

    # Save results to CSV
    csv_path = results_dir / f"{tagset}_learning_curve.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nSaved results: {csv_path}")

    # PLOT LEARNING CURVE
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["training_percentage"],
        df["accuracy"],
        marker=".",
        markersize=4,
        linewidth=1.5
    )

    plt.xlabel("Training data (%)")
    plt.ylabel("Token accuracy")
    plt.title(f"{tagset.capitalize()} POS Tagger Learning Curve")

    plt.xlim(1, 100)
    plt.ylim(0, 1)

    plt.xticks(range(0, 101, 10))
    plt.grid(alpha=0.3)

    plt.tight_layout()

    # Save graph
    graph_path = results_dir / f"{tagset}_learning_curve.png"
    plt.savefig(graph_path, dpi=300, bbox_inches="tight")

    print(f"Saved graph: {graph_path}")

    plt.show()

    return df

# RUN ANALYSIS
if __name__ == "__main__":

    # Fine-grained POS tagger
    # fine_results = plot_learning_curve("fine", results_dir_fine)

    # Coarse-grained POS tagger
    coarse_results = plot_learning_curve("coarse", results_dir_coarse)