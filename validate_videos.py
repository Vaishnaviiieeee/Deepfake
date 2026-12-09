
import cv2
import os

base_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2"

real_path = os.path.join(base_path, "Celeb-real")
fake_path = os.path.join(base_path, "Celeb-synthesis")

print("CHECKING REAL VIDEOS")
print("--------------------")

real_files = [f for f in os.listdir(real_path) if f.lower().endswith(".mp4")]

for file in real_files[:5]:

    path = os.path.join(real_path, file)

    cap = cv2.VideoCapture(path)

    if cap.isOpened():

        success, frame = cap.read()

        if success:
            print(file, "- Readable")
        else:
            print(file, "- Frame reading failed")

        print("Frames:", cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print("FPS:", cap.get(cv2.CAP_PROP_FPS))

    else:
        print(file, "- Cannot open")

    cap.release()


print("\nCHECKING FAKE VIDEOS")
print("--------------------")

fake_files = [f for f in os.listdir(fake_path) if f.lower().endswith(".mp4")]

for file in fake_files[:5]:

    path = os.path.join(fake_path, file)

    cap = cv2.VideoCapture(path)

    if cap.isOpened():

        success, frame = cap.read()

        if success:
            print(file, "- Readable")
        else:
            print(file, "- Frame reading failed")

        print("Frames:", cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print("FPS:", cap.get(cv2.CAP_PROP_FPS))

    else:
        print(file, "- Cannot open")

    cap.release()
