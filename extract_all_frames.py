
import cv2
import pandas as pd
import os

# Dataset locations
dataset_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2"
csv_path = r"D:\Deepfake_Research\dataset_split.csv"

# Main output folder
output_path = r"D:\Deepfake_Research\Extracted_Frames"

os.makedirs(output_path, exist_ok=True)

# Read dataset split
data = pd.read_csv(csv_path)

# Store information about extracted frames
frame_details = []

# Store videos where extraction failed
failed_videos = []

# Count processed videos
processed_videos = 0

# Process each video
for index, row in data.iterrows():

    video_name = row["Video_Path"]
    label = int(row["Label"])
    split = row["Split"]

    video_path = os.path.join(dataset_path, video_name)

    if label == 1:
        category = "real"
    else:
        category = "fake"

    # Create train/validation/test and real/fake folders
    video_id = os.path.splitext(os.path.basename(video_name))[0]

    video_output = os.path.join(
        output_path, split, category, video_id
    )

    os.makedirs(video_output, exist_ok=True)

    print("\nProcessing:", video_name)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open video")
        failed_videos.append(video_name)
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < 5:
        print("Not enough frames")
        failed_videos.append(video_name)
        cap.release()
        continue

    # Select five evenly spaced frames
    frame_positions = [
        int(total_frames * 0.1),
        int(total_frames * 0.3),
        int(total_frames * 0.5),
        int(total_frames * 0.7),
        int(total_frames * 0.9)
    ]

    extracted_count = 0

    for frame_number in frame_positions:

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        success, frame = cap.read()

        if success:

            image_name = (
                video_id + "_frame_" + str(frame_number) + ".png"
            )

            image_path = os.path.join(video_output, image_name)

            saved = cv2.imwrite(image_path, frame)

            if saved:
                extracted_count += 1

                frame_details.append({
                    "Image_Path": image_path,
                    "Video_Path": video_name,
                    "Frame_Number": frame_number,
                    "Label": label,
                    "Split": split
                })

            else:
                print("Could not save:", image_name)

        else:
            print("Could not read frame:", frame_number)

    cap.release()

    if extracted_count != 5:
        failed_videos.append(video_name)

    processed_videos += 1

    if processed_videos % 100 == 0:
        print("\nVideos processed:", processed_videos, "/", len(data))

# Save frame manifest
frame_data = pd.DataFrame(frame_details)

manifest_path = os.path.join(output_path, "frame_manifest.csv")

frame_data.to_csv(manifest_path, index=False)

# Save failed video list
failed_data = pd.DataFrame(failed_videos, columns=["Video_Path"])

failed_data.to_csv(
    os.path.join(output_path, "failed_videos.csv"),
    index=False
)

print("\n========== EXTRACTION SUMMARY ==========")

print("Total videos in dataset:", len(data))
print("Videos processed:", processed_videos)
print("Total frames extracted:", len(frame_data))
print("Videos with extraction problems:", len(failed_videos))

print("\nFrame manifest saved at:")
print(manifest_path)

print("\nFrame extraction completed!")
