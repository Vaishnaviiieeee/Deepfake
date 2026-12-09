
import cv2
import os
import csv

base_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2"

folders = ["Celeb-real", "YouTube-real", "Celeb-synthesis"]

report_path = r"D:\Deepfake_Research\dataset_validation_report.csv"

total = 0
readable = 0
failed = 0

with open(report_path, "w", newline="") as csvfile:

    writer = csv.writer(csvfile)

    writer.writerow([
        "Folder",
        "Video",
        "Status",
        "Frame Count",
        "FPS",
        "Width",
        "Height"
    ])

    for folder in folders:

        folder_path = os.path.join(base_path, folder)

        print("\nChecking:", folder)

        for file in os.listdir(folder_path):

            if file.lower().endswith(".mp4"):

                total = total + 1

                video_path = os.path.join(folder_path, file)

                cap = cv2.VideoCapture(video_path)

                if cap.isOpened():

                    success, frame = cap.read()

                    if success:

                        status = "Readable"
                        readable = readable + 1

                    else:

                        status = "Frame Read Failed"
                        failed = failed + 1

                    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

                else:

                    status = "Cannot Open"
                    failed = failed + 1

                    frames = 0
                    fps = 0
                    width = 0
                    height = 0

                writer.writerow([
                    folder,
                    file,
                    status,
                    frames,
                    fps,
                    width,
                    height
                ])

                cap.release()

                if total % 100 == 0:
                    print("Videos checked:", total)

print("\nVALIDATION COMPLETED")
print("--------------------")

print("Total videos:", total)
print("Readable videos:", readable)
print("Failed videos:", failed)

print("\nReport saved at:")
print(report_path)
