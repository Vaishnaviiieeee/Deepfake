
import cv2
import mediapipe as mp
import csv
import os

# File paths
report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\cropping_report.csv"

output_folder = r"D:\Deepfake_Research\face_inspection\mediapipe_38_test"

model_path = r"D:\Deepfake_Research\models\blaze_face_short_range.tflite"

result_path = r"D:\Deepfake_Research\face_inspection\mediapipe_38_results.csv"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Load MediaPipe model
base_options = mp.tasks.BaseOptions(
    model_asset_path=model_path
)

options = mp.tasks.vision.FaceDetectorOptions(
    base_options=base_options,
    min_detection_confidence=0.3
)

# Store results
results_list = []

# Counters
total_images = 0
detected_images = 0
missed_images = 0

with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:

    # Read cropping report
    with open(report_path, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            # Select only images missed by YuNet
            if int(row["Faces_Detected"]) == 0:

                image_path = row["Original_Image"]

                image = cv2.imread(image_path)

                total_images = total_images + 1

                if image is None:
                    print("Image could not be loaded:", image_path)
                    continue

                # Convert image for MediaPipe
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_image
                )

                # Detect faces
                detection_result = detector.detect(mp_image)

                face_count = len(detection_result.detections)

                scores = []

                # Draw detected rectangles
                for detection in detection_result.detections:

                    box = detection.bounding_box

                    x = box.origin_x
                    y = box.origin_y
                    w = box.width
                    h = box.height

                    cv2.rectangle(
                        image,
                        (x, y),
                        (x + w, y + h),
                        (0, 255, 0),
                        2
                    )

                    for category in detection.categories:
                        scores.append(round(category.score, 3))

                # Update counters
                if face_count > 0:
                    detected_images = detected_images + 1
                else:
                    missed_images = missed_images + 1

                # Save annotated image
                filename = os.path.basename(image_path)

                output_name = str(total_images) + "_" + filename.replace(".png", ".jpg")

                annotated_path = os.path.join(
                    output_folder,
                    output_name
                )

                cv2.imwrite(annotated_path, image)

                # Store information
                results_list.append({
                    "Original_Image": image_path,
                    "MediaPipe_Detections": face_count,
                    "Detection_Scores": str(scores),
                    "Annotated_Image": annotated_path
                })

                print(
                    total_images,
                    "of 38 | Faces detected:",
                    face_count
                )

# Save results to CSV
with open(result_path, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "Original_Image",
        "MediaPipe_Detections",
        "Detection_Scores",
        "Annotated_Image"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(results_list)

# Final summary
print("\n========== FINAL SUMMARY ==========")

print("Total images tested:", total_images)
print("Images with detections:", detected_images)
print("Images without detections:", missed_images)

print("\nResults saved:", result_path)
print("Annotated images saved:", output_folder)
