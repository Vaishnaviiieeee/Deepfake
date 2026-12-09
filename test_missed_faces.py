
import pandas as pd
import cv2
import os

# Read the cropping report
report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\cropping_report.csv"

df = pd.read_csv(report_path)

# Select only images where no face was detected
missing = df[df["Status"] == "No face detected"]

# Load YuNet model
model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

detector = cv2.FaceDetectorYN.create(
    model_path,
    "",
    (320, 320),
    0.7,       # Lower confidence threshold
    0.3,
    5000
)

print("Testing missed images with threshold 0.7...")
print("--------------------------------------------")

detected_again = 0
still_missing = 0

for index, row in missing.iterrows():

    image_path = row["Original_Image"]

    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        continue

    height, width = image.shape[:2]

    detector.setInputSize((width, height))

    result = detector.detect(image)

    if result[1] is not None and len(result[1]) > 0:

        detected_again = detected_again + 1

        print("Face detected:", os.path.basename(image_path))

    else:

        still_missing = still_missing + 1

        print("Still not detected:", os.path.basename(image_path))


print("--------------------------------------------")
print("Total images tested:", len(missing))
print("Faces detected now:", detected_again)
print("Still not detected:", still_missing)
