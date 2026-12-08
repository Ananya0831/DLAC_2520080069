
from pathlib import Path
from collections import Counter

base = Path("dataset/road-traffic")

for split in ["train", "valid", "test"]:

    label_dir = base / split / "labels"

    print(f"\n========== {split.upper()} ==========")

    files = list(label_dir.glob("*.txt"))

    column_counts = Counter()
    examples = []

    for file in files:
        with open(file, "r") as f:
            for line_no, line in enumerate(f, 1):

                parts = line.strip().split()

                if not parts:
                    continue

                column_counts[len(parts)] += 1

                if len(parts) != 5 and len(examples) < 5:
                    examples.append(
                        (file.name, line_no, line.strip())
                    )

    print("Annotation column counts:", column_counts)

    print("\nExamples of annotations with != 5 values:")

    for filename, line_no, content in examples:
        print(f"{filename}, line {line_no}: {content}")
