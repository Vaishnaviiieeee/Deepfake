
import os
import csv

base_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2"

list_path = os.path.join(base_path, "List_of_testing_videos.txt")

total = 0
real = 0
fake = 0
missing = 0
duplicates = 0
wrong_labels = 0

seen_files = []

report_path = r"D:\Deepfake_Research\test_list_verification.csv"

with open(list_path, "r") as file:
    lines = file.readlines()

with open(report_path, "w", newline="") as csvfile:

    writer = csv.writer(csvfile)

    writer.writerow([
        "Label",
        "Video Path",
        "Status",
        "Label Check"
    ])

    for line in lines:

        line = line.strip()

        if line == "":
            continue

        parts = line.split(maxsplit=1)

        if len(parts) != 2:
            continue

        label = parts[0]
        relative_path = parts[1]

        if label not in ["0", "1"]:
            continue

        total = total + 1

        if label == "1":
            real = real + 1
        else:
            fake = fake + 1

        full_path = os.path.join(
            base_path,
            relative_path.replace("/", os.sep)
        )

        if relative_path in seen_files:
            duplicates = duplicates + 1

        else:
            seen_files.append(relative_path)

        if os.path.isfile(full_path):
            status = "Exists"
        else:
            status = "Missing"
            missing = missing + 1

        if label == "1":
            if not relative_path.startswith(("Celeb-real/", "YouTube-real/")):
                label_check = "Mismatch"
                wrong_labels = wrong_labels + 1
            else:
                label_check = "Correct"

        else:
            if not relative_path.startswith("Celeb-synthesis/"):
                label_check = "Mismatch"
                wrong_labels = wrong_labels + 1
            else:
                label_check = "Correct"

        writer.writerow([
            label,
            relative_path,
            status,
            label_check
        ])

print("\nTEST LIST VERIFICATION")
print("----------------------")

print("Total entries:", total)
print("Real videos:", real)
print("Fake videos:", fake)
print("Missing videos:", missing)
print("Duplicate entries:", duplicates)
print("Label mismatches:", wrong_labels)

print("\nReport saved at:")
print(report_path)
