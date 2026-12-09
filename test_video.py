
import cv2
import os

video_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2\Celeb-real"

# Get video files
files = os.listdir(video_path)

# Select the first video
video_file = files[0]

full_path = os.path.join(video_path, video_file)

# Open video
cap = cv2.VideoCapture(full_path)

if cap.isOpened():
    print("Video opened successfully!")

    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)

    print("Total frames:", total_frames)
    print("FPS:", fps)
else:
    print("Unable to open video!")

cap.release()
