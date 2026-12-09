
import csv

input_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_recovery_report.csv"

output_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_verified_report.csv"

# IDs of false detections
false_ids = [2, 5, 29, 30, 33, 37]

kept = 0
removed = 0

with open(input_path, "r", newline="", encoding="utf-8") as infile:

    reader = csv.DictReader(infile)

    with open(output_path, "w", newline="", encoding="utf-8") as outfile:

        writer = csv.DictWriter(
            outfile,
            fieldnames=reader.fieldnames
        )

        writer.writeheader()

        for index, row in enumerate(reader, start=1):

            if index in false_ids:

                removed = removed + 1
                print("Excluded false detection:", index)

            else:

                writer.writerow(row)
                kept = kept + 1

print("\n===== VERIFIED RECOVERY SUMMARY =====")

print("Accepted crops:", kept)
print("Excluded false detections:", removed)
print("Verified report:", output_path)
