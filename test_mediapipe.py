
import cv2
import mediapipe as mp

# File paths
model_path = r"D:\Deepfake_Research\models\blaze_face_short_range.tflite"

image_path = r"D:\Deepfake_Research\Extracted_Frames\train\real\id37_0002\id37_0002_frame_412.png"

output_path = r"D:\Deepfake_Research\face_inspection\mediapipe_test_2.jpg"

# Load the image
image = cv2.imread(image_path)

if image is None:
    print("Image could not be loaded")

else:
    # Create MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    # Load face detection model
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

        print("Faces detected:", len(results.detections))

        # Draw detected face boxes
        for detection in results.detections:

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

    # Save result
    cv2.imwrite(output_path, image)

    print("Output saved:", output_path)
