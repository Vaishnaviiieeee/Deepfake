
import csv

manifest_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\final_crop_manifest.csv"

summary = {}

with open(manifest_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        split = row["Split"]
        label = row["Label"]

        if split not in summary:

            summary[split] = {
                "Real": 0,
                "Fake": 0,
                "Total": 0
            }

        if label == "1":
            summary[split]["Real"] += 1

        else:
            summary[split]["Fake"] += 1

        summary[split]["Total"] += 1

print("\n===== FINAL DATASET SUMMARY =====")

for split in ["train", "validation", "test"]:

    print("\n", split.upper())

    print("Real:", summary[split]["Real"])
    print("Fake:", summary[split]["Fake"])
    print("Total:", summary[split]["Total"])

print("\n===== OVERALL TOTAL =====")

real_total = 0
fake_total = 0

for split in summary:

    real_total += summary[split]["Real"]
    fake_total += summary[split]["Fake"]

print("Real:", real_total)
print("Fake:", fake_total)
print("Total:", real_total + fake_total)
