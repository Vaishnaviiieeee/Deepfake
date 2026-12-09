
import cv2
import pandas as pd
import os

# Dataset locations
dataset_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2"
csv_path = r"D:\Deepfake_Research\dataset_split.csv"

# Output folder for test images
output_path = r"D:\Deepfake_Research\Extracted_Frames_Test"

os.makedirs(output_path, exist_ok=True)

# Read dataset split
data = pd.read_csv(csv_path)

# Select only 2 videos
data = data.head(2)

# Store frame information
frame_details = []

for index, row in data.iterrows():

    video_name = row["Video_Path"]
    label = row["Label"]
    split = row["Split"]

    video_path = os.path.join(dataset_path, video_name)

    print("\nProcessing:", video_name)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open video")
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Select 5 evenly spaced frames
    frame_positions = [
        int(total_frames * 0.1),
        int(total_frames * 0.3),
        int(total_frames * 0.5),
        int(total_frames * 0.7),
        int(total_frames * 0.9)
    ]

    video_id = os.path.splitext(os.path.basename(video_name))[0]

    video_output = os.path.join(output_path, video_id)
    os.makedirs(video_output, exist_ok=True)

    for frame_number in frame_positions:

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        success, frame = cap.read()

        if success:

            image_name = video_id + "_frame_" + str(frame_number) + ".png"

            image_path = os.path.join(video_output, image_name)

            cv2.imwrite(image_path, frame)

            frame_details.append({
                "Image_Path": image_path,
                "Video_Path": video_name,
                "Frame_Number": frame_number,
                "Label": label,
                "Split": split
            })

            print("Saved:", image_name)

        else:
            print("Could not read frame:", frame_number)

    cap.release()

# Save frame information
frame_data = pd.DataFrame(frame_details)

frame_data.to_csv(
    os.path.join(output_path, "frame_manifest.csv"),
    index=False
)

print("\nFrame extraction test completed!")
print("Total extracted frames:", len(frame_data))
