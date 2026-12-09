
import csv

yunet_report = r"D:\Deepfake_Research\Face_Cropped_Dataset\cropping_report.csv"

mediapipe_report = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_verified_report.csv"

output_report = r"D:\Deepfake_Research\Face_Cropped_Dataset\final_crop_manifest.csv"

records = []

# Read successful YuNet crops
with open(yunet_report, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        if row["Status"] == "Cropped successfully":

            records.append({
                "Original_Image": row["Original_Image"],
                "Cropped_Image": row["Cropped_Image"],
                "Label": row["Label"],
                "Split": row["Split"],
                "Detector": "YuNet"
            })

# Read verified MediaPipe crops
with open(mediapipe_report, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        records.append({
            "Original_Image": row["Original_Image"],
            "Cropped_Image": row["Cropped_Image"],
            "Label": row["Label"],
            "Split": row["Split"],
            "Detector": "MediaPipe"
        })

# Save consolidated manifest
fieldnames = [
    "Original_Image",
    "Cropped_Image",
    "Label",
    "Split",
    "Detector"
]

with open(output_report, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(records)

# Count detectors
yunet_count = 0
mediapipe_count = 0

for row in records:

    if row["Detector"] == "YuNet":
        yunet_count = yunet_count + 1

    else:
        mediapipe_count = mediapipe_count + 1

print("\n===== FINAL CROP MANIFEST =====")

print("Total crop records:", len(records))
print("YuNet crops:", yunet_count)
print("MediaPipe crops:", mediapipe_count)

print("Manifest saved:", output_report)
