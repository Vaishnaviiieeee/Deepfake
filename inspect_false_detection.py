
import cv2
import mediapipe as mp

# File paths
model_path = r"D:\Deepfake_Research\models\blaze_face_short_range.tflite"

image_path = r"D:\Deepfake_Research\Extracted_Frames\train\fake\id52_id54_0005\id52_id54_0005_frame_139.png"

output_path = r"D:\Deepfake_Research\face_inspection\false_detection_check.jpg"

# Load image
image = cv2.imread(image_path)

if image is None:
    print("Image could not be loaded. Check the image path.")

else:
    # Convert image for MediaPipe
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    # Load model
    base_options = mp.tasks.BaseOptions(
        model_asset_path=model_path
    )

    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=0.3
    )

    # Detect faces
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:

        results = detector.detect(mp_image)

        print("Total detections:", len(results.detections))

        number = 1

        for detection in results.detections:

            box = detection.bounding_box

            x = box.origin_x
            y = box.origin_y
            w = box.width
            h = box.height

            # Draw rectangle
            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

            # Add detection number
            cv2.putText(
                image,
                "Detection " + str(number),
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            print("Detection", number, "Score:", detection.categories[0].score)

            number = number + 1

    # Save the result
    cv2.imwrite(output_path, image)

    print("Saved:", output_path)
