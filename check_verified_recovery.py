
import csv

report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_verified_report.csv"

split_count = {}
label_count = {}

total = 0

with open(report_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        total = total + 1

        split = row["Split"]
        label = row["Label"]

        if split not in split_count:
            split_count[split] = 0

        split_count[split] = split_count[split] + 1

        if label not in label_count:
            label_count[label] = 0

        label_count[label] = label_count[label] + 1

print("\n===== VERIFIED MEDIAPIPE CROPS =====")

print("Total:", total)

print("\nSplit distribution:")

for split in split_count:
    print(split, ":", split_count[split])

print("\nLabel distribution:")

for label in label_count:

    if label == "1":
        print("Real:", label_count[label])

    else:
        print("Fake:", label_count[label])

