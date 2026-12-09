
import cv2
import os

# Model location
model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

# Sample image location
image_path = r"D:\Deepfake_Research\Extracted_Frames\train\real"

# Find one PNG image inside the dataset
image_file = None

for root, folders, files in os.walk(image_path):
    for file in files:
        if file.endswith(".png"):
            image_file = os.path.join(root, file)
            break
    if image_file is not None:
        break

if image_file is None:
    print("No image found!")
else:
    image = cv2.imread(image_file)

    if image is None:
        print("Could not read image!")
    else:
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

        print("Image:", image_file)

        if faces is None:
            print("No face detected!")
        else:
            print("Faces detected:", len(faces))

            for face in faces:
                x, y, w, h = face[:4].astype(int)

                cv2.rectangle(
                    image,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            output_path = r"D:\Deepfake_Research\face_inspection\yunet_test.jpg"

            cv2.imwrite(output_path, image)

            print("Result saved:", output_path)
