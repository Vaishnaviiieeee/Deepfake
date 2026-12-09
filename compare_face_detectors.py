
import cv2
import os

# Original problematic image
image_path = r"D:\Deepfake_Research\Extracted_Frames\train\real\00154\00154_frame_187.png"

# Output folder
output_folder = r"D:\Deepfake_Research\face_inspection\detector_comparison"

os.makedirs(output_folder, exist_ok=True)

image = cv2.imread(image_path)

if image is None:
    print("Image could not be loaded")
    exit()

height, width = image.shape[:2]

# ---------------------------------
# 1. Haar Cascade Detection
# ---------------------------------

haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

haar_detector = cv2.CascadeClassifier(haar_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

haar_faces = haar_detector.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=4,
    minSize=(30, 30)
)

haar_image = image.copy()

for (x, y, w, h) in haar_faces:

    cv2.rectangle(
        haar_image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        3
    )

print("Haar Cascade faces:", len(haar_faces))

# ---------------------------------
# 2. YuNet Detection at 0.7
# ---------------------------------

model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

yunet = cv2.FaceDetectorYN.create(
    model_path,
    "",
    (width, height),
    0.7,
    0.3,
    5000
)

result = yunet.detect(image)

yunet_image = image.copy()

if result[1] is not None:

    for face in result[1]:

        x, y, w, h = face[:4].astype(int)

        cv2.rectangle(
            yunet_image,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            3
        )

print("YuNet faces:", 0 if result[1] is None else len(result[1]))

# ---------------------------------
# Save comparison images
# ---------------------------------

cv2.imwrite(
    os.path.join(output_folder, "haar_result.jpg"),
    haar_image
)

cv2.imwrite(
    os.path.join(output_folder, "yunet_result.jpg"),
    yunet_image
)

print("\nComparison images saved successfully!")
print(output_folder)
