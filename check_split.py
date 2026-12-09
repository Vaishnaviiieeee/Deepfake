
import csv

path = r"D:\Deepfake_Research\dataset_split.csv"

counts = {
    "train": {"real": 0, "fake": 0},
    "validation": {"real": 0, "fake": 0},
    "test": {"real": 0, "fake": 0}
}

with open(path, "r") as file:

    reader = csv.DictReader(file)

    for row in reader:

        split = row["Split"]
        label = row["Label"]

        if label == "1":
            counts[split]["real"] += 1
        else:
            counts[split]["fake"] += 1

for split in counts:

    print("\n", split.upper())
    print("Real:", counts[split]["real"])
    print("Fake:", counts[split]["fake"])
    print("Total:", counts[split]["real"] + counts[split]["fake"])

