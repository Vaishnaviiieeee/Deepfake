
import cv2

video_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2\Celeb-real\id27_0005.mp4"

cap = cv2.VideoCapture(video_path)

print("Video opened:", cap.isOpened())

if cap.isOpened():

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("Total frames:", total_frames)

    positions = [
        int(total_frames * 0.1),
        int(total_frames * 0.3),
        int(total_frames * 0.5),
        int(total_frames * 0.7),
        int(total_frames * 0.9)
    ]

    for position in positions:

        cap.set(cv2.CAP_PROP_POS_FRAMES, position)

        success, frame = cap.read()

        if success:
            print("Frame", position, "read successfully")
        else:
            print("Frame", position, "could not be read")

    cap.release()

else:
    print("Could not open video")
