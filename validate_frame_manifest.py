
import pandas as pd

file_path = r"D:\Deepfake_Research\Extracted_Frames\frame_manifest.csv"

data = pd.read_csv(file_path)

print("Total extracted frames:", len(data))

# Count frames from each video
video_counts = data.groupby("Video_Path").size()

print("Unique videos:", len(video_counts))

# Check videos with incorrect frame counts
incorrect = video_counts[video_counts != 5]

print("Videos with frame count other than 5:", len(incorrect))

print("\nFrame count by split:")
print(data["Split"].value_counts())

print("\nFrame count by label:")
print(data["Label"].value_counts())

print("\nFrames by split and label:")
print(pd.crosstab(data["Split"], data["Label"]))

if len(incorrect) == 0:
    print("\nAll extracted videos have exactly 5 frames.")
else:
    print("\nSome videos have an incorrect frame count:")
    print(incorrect)

# Check duplicate image paths
duplicates = data["Image_Path"].duplicated().sum()

print("\nDuplicate image paths:", duplicates)
