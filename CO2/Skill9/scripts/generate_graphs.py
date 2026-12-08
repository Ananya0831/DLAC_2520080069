
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path("results")
GRAPHS = RESULTS / "graphs"
GRAPHS.mkdir(parents=True, exist_ok=True)

# Load evaluation results
validation = pd.read_csv(RESULTS / "validation_metrics.csv")
test = pd.read_csv(RESULTS / "test_metrics.csv")

# 1. Class-wise mAP comparison
comparison = validation[["Class", "mAP50"]].merge(
    test[["Class", "mAP50"]],
    on="Class",
    suffixes=("_Validation", "_Test")
)

comparison.plot(
    x="Class",
    y=["mAP50_Validation", "mAP50_Test"],
    kind="bar",
    figsize=(13, 6)
)
plt.title("Class-wise mAP@50: Validation vs Test")
plt.ylabel("mAP@50")
plt.xlabel("Object Class")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(GRAPHS / "classwise_map_comparison.png", dpi=300)
plt.close()

# 2. Overall metric comparison
metrics = ["Precision", "Recall", "mAP50", "mAP50-95"]

validation_avg = validation[metrics].mean()
test_avg = test[metrics].mean()

metric_comparison = pd.DataFrame({
    "Validation": validation_avg,
    "Test": test_avg
})

metric_comparison.plot(kind="bar", figsize=(9, 5))
plt.title("Overall Performance: Validation vs Test")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(GRAPHS / "overall_metrics_comparison.png", dpi=300)
plt.close()

# 3. Test-set precision and recall
test.plot(
    x="Class",
    y=["Precision", "Recall"],
    kind="bar",
    figsize=(13, 6)
)
plt.title("Test-set Precision and Recall by Class")
plt.ylabel("Score")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(GRAPHS / "test_precision_recall.png", dpi=300)
plt.close()

print("Graphs generated successfully!")
print("Saved in:", GRAPHS)
