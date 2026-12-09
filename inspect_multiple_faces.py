
import cv2
import os

model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

image_folder = r"D:\Deepfake_Research\Extracted_Frames"

output_folder = r"D:\Deepfake_Research\face_inspection\multiple_faces"

os.makedirs(output_folder, exist_ok=True)

files = [
    "id37_0002_frame_412.png",
    "00154_frame_187.png"
]

detector = cv2.FaceDetectorYN.create(
    model_path, "", (320, 320), 0.7, 0.3, 5000
)

for filename in files:

    image_path = None

    # Find the image inside the extracted frames folders
    for root, dirs, filenames in os.walk(image_folder):

        if filename in filenames:
            image_path = os.path.join(root, filename)
            break

    if image_path is None:
        print("Image not found:", filename)
        continue

    image = cv2.imread(image_path)

    height, width = image.shape[:2]
    detector.setInputSize((width, height))

    result = detector.detect(image)

    if result[1] is not None:

        for face in result[1]:

            x, y, w, h = face[:4].astype(int)
            confidence = float(face[14])

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

            cv2.putText(
                image,
                str(round(confidence, 3)),
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    output_path = os.path.join(output_folder, filename)

    cv2.imwrite(output_path, image)

    print("Saved:", output_path)

print("Inspection completed!")
