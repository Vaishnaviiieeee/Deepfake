
import cv2

video_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2\Celeb-real\id27_0005.mp4"

cap = cv2.VideoCapture(video_path)

print("FPS:", cap.get(cv2.CAP_PROP_FPS))
print("Frame count:", cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("Duration:", cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1))

print("\nTrying sequential frame reading:")

count = 0

while count < 10:

    success, frame = cap.read()

    if success:
        count += 1
        print("Frame read:", count)
    else:
        print("No more frames available")
        break

cap.release()

print("\nTotal frames successfully read:", count)
