
import cv2
import mediapipe as mp
import csv
import os

# File paths
report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\cropping_report.csv"

model_path = r"D:\Deepfake_Research\models\blaze_face_short_range.tflite"

extracted_folder = r"D:\Deepfake_Research\Extracted_Frames"

output_folder = r"D:\Deepfake_Research\Face_Cropped_Dataset\recovered_mediapipe"

manifest_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_recovery_report.csv"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# MediaPipe settings
base_options = mp.tasks.BaseOptions(
    model_asset_path=model_path
)

options = mp.tasks.vision.FaceDetectorOptions(
    base_options=base_options,
    min_detection_confidence=0.3
)

recovered = 0
failed = 0

recovery_records = []

# Read original cropping report
with open(report_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:

        for row in reader:

            # Select only images missed by YuNet
            if int(row["Faces_Detected"]) == 0:

                image_path = row["Original_Image"]

                image = cv2.imread(image_path)

                if image is None:
                    print("Could not load:", image_path)
                    failed = failed + 1
                    continue

                # Convert image for MediaPipe
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_image
                )

                # Detect faces
                results = detector.detect(mp_image)

                detections = results.detections

                if len(detections) == 0:
                    print("No face detected:", image_path)
                    failed = failed + 1
                    continue

                filename = os.path.basename(image_path)

                # Special case:
                # Detection 1 was visually confirmed as the actual face.
                if filename == "id52_id54_0005_frame_139.png":

                    selected_index = 0

                else:

                    # Select the largest detected face
                    selected_index = 0
                    largest_area = 0

                    for i in range(len(detections)):

                        box = detections[i].bounding_box

                        area = box.width * box.height

                        if area > largest_area:
                            largest_area = area
                            selected_index = i

                # Get selected bounding box
                selected_box = detections[selected_index].bounding_box

                x = selected_box.origin_x
                y = selected_box.origin_y
                w = selected_box.width
                h = selected_box.height

                # Keep coordinates inside image boundaries
                x1 = max(0, x)
                y1 = max(0, y)

                x2 = min(image.shape[1], x + w)
                y2 = min(image.shape[0], y + h)

                # Crop face
                face_crop = image[y1:y2, x1:x2]

                if face_crop.size == 0:
                    print("Invalid crop:", image_path)
                    failed = failed + 1
                    continue

                # Preserve original folder structure
                relative_path = os.path.relpath(
                    image_path,
                    extracted_folder
                )

                folder_name = os.path.dirname(relative_path)

                crop_folder = os.path.join(
                    output_folder,
                    folder_name
                )

                os.makedirs(crop_folder, exist_ok=True)

                crop_name = os.path.splitext(
                    os.path.basename(image_path)
                )[0] + "_mediapipe_crop.png"

                crop_path = os.path.join(
                    crop_folder,
                    crop_name
                )

                # Save recovered crop
                cv2.imwrite(crop_path, face_crop)

                recovered = recovered + 1

                # Record recovery details
                recovery_records.append({
                    "Original_Image": image_path,
                    "Cropped_Image": crop_path,
                    "Label": row["Label"],
                    "Split": row["Split"],
                    "MediaPipe_Detections": len(detections),
                    "Selected_Detection": selected_index + 1,
                    "Detection_Score": detections[selected_index].categories[0].score
                })

                print(
                    recovered,
                    "recovered:",
                    filename
                )

# Save recovery report
with open(manifest_path, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "Original_Image",
        "Cropped_Image",
        "Label",
        "Split",
        "MediaPipe_Detections",
        "Selected_Detection",
        "Detection_Score"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(recovery_records)

# Final summary
print("\n========== RECOVERY SUMMARY ==========")

print("Successfully recovered:", recovered)
print("Failed:", failed)

print("Recovery report:", manifest_path)
print("Recovered crops:", output_folder)
