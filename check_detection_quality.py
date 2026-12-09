
import pandas as pd
import cv2

report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\cropping_report.csv"
model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

df = pd.read_csv(report_path)
missing = df[df["Status"] == "No face detected"]

detector = cv2.FaceDetectorYN.create(
    model_path,
    "",
    (320, 320),
    0.7,
    0.3,
    5000
)

one_face = 0
multiple_faces = 0
total_faces = 0

for index, row in missing.iterrows():

    image = cv2.imread(row["Original_Image"])

    if image is None:
        continue

    height, width = image.shape[:2]
    detector.setInputSize((width, height))

    result = detector.detect(image)

    if result[1] is not None:

        face_count = len(result[1])
        total_faces = total_faces + face_count

        if face_count == 1:
            one_face = one_face + 1
        else:
            multiple_faces = multiple_faces + 1

        print(
            row["Original_Image"].split("\\")[-1],
            "| Faces:", face_count,
            "| Confidence:", round(float(result[1][0][14]), 3)
        )

print("\nFINAL SUMMARY")
print("Images with one detected face:", one_face)
print("Images with multiple detected faces:", multiple_faces)
print("Total detected faces:", total_faces)
