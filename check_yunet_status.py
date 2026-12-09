
import csv

report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\cropping_report.csv"

status_count = {}

with open(report_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    print("CSV columns:", reader.fieldnames)

    for row in reader:

        status = row["Status"]

        if status not in status_count:
            status_count[status] = 0

        status_count[status] = status_count[status] + 1

print("\n===== YUNET STATUS VALUES =====")

for status in status_count:
    print(status, ":", status_count[status])
