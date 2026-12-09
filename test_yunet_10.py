
import cv2
import os
import random

# YuNet model
model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

# Dataset location
dataset_path = r"D:\Deepfake_Research\Extracted_Frames"

# Output folder
output_folder = r"D:\Deepfake_Research\face_inspection\yunet_10_test"

os.makedirs(output_folder, exist_ok=True)

# Select 2 images from each group
groups = [
    ("train", "real"),
    ("train", "fake"),
    ("validation", "real"),
    ("test", "real"),
    ("test", "fake")
]

random.seed(42)

for split, label in groups:

    folder_path = os.path.join(dataset_path, split, label)

    image_list = []

    for root, folders, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(".png"):
                image_list.append(os.path.join(root, file))

    if len(image_list) < 2:
        print("Not enough images:", split, label)
        continue

    selected_images = random.sample(image_list, 2)

    for image_path in selected_images:

        image = cv2.imread(image_path)

        if image is None:
            print("Could not read:", image_path)
            continue

        height, width = image.shape[:2]

        detector = cv2.FaceDetectorYN.create(
            model_path,
            "",
            (width, height),
            0.9,
            0.3,
            5000
        )

        result = detector.detect(image)
        faces = result[1]

        if faces is None:
            face_count = 0
        else:
            face_count = len(faces)

            for face in faces:
                x, y, w, h = face[:4].astype(int)

                cv2.rectangle(
                    image,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

        output_name = split + "_" + label + "_" + os.path.basename(image_path)

        output_path = os.path.join(output_folder, output_name)

        cv2.imwrite(output_path, image)

        print(split, label, "| Faces detected:", face_count)
        print("Saved:", output_path)

print("\n10-image test completed!")
