import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from supervised_learning import build_models

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    rows = []
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0),
        })
        print(f"\\n{name} confusion matrix:\\n{confusion_matrix(y_test, pred)}")
    result = pd.DataFrame(rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    result.insert(0, "Rank", range(1, len(result) + 1))
    print("\\nRESULTS (ranked by F1 Score)")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    result.to_csv(OUT / "model_comparison.csv", index=False)
    (OUT / "model_comparison.json").write_text(json.dumps(result.to_dict("records"), indent=2))
    ax = result.sort_values("F1 Score").plot(
        x="Model", y=["Accuracy", "Precision", "Recall", "F1 Score"],
        kind="barh", figsize=(10, 6), xlim=(0, 1),
        title="Five Supervised Classifiers — Test Set Comparison"
    )
    ax.set_xlabel("Score")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(OUT / "model_comparison.png", dpi=200)
    plt.close()
    print(f"\\nSaved outputs to {OUT}")

if __name__ == "__main__":
    main()
