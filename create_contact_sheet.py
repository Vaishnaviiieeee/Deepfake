
import pandas as pd
import cv2
import os

# File locations
manifest_path = r"D:\Deepfake_Research\Extracted_Frames\frame_manifest.csv"

output_path = r"D:\Deepfake_Research\face_inspection"

os.makedirs(output_path, exist_ok=True)

# Read frame information
data = pd.read_csv(manifest_path)

# Define our six groups
groups = [
    ("train", 0, "TRAIN - FAKE"),
    ("train", 1, "TRAIN - REAL"),
    ("validation", 0, "VALIDATION - FAKE"),
    ("validation", 1, "VALIDATION - REAL"),
    ("test", 0, "TEST - FAKE"),
    ("test", 1, "TEST - REAL")
]

# Contact sheet settings
tile_width = 360
tile_height = 280

sheet = 255 * (
    pd.np.ones((6 * tile_height, 3 * tile_width, 3))
    if hasattr(pd, "np") else
    __import__("numpy").ones((6 * tile_height, 3 * tile_width, 3))
)

import numpy as np
sheet = np.ones(
    (6 * tile_height, 3 * tile_width, 3),
    dtype=np.uint8
) * 255

for row_number, group in enumerate(groups):

    split_name = group[0]
    label = group[1]
    group_name = group[2]

    # Select videos from this group
    group_data = data[
        (data["Split"] == split_name) &
        (data["Label"] == label)
    ]

    # Select 3 different videos
    videos = group_data["Video_Path"].drop_duplicates()

    selected_videos = videos.sample(
        n=3,
        random_state=42
    )

    print("\n", group_name)

    for column_number, video_name in enumerate(selected_videos):

        video_frames = group_data[
            group_data["Video_Path"] == video_name
        ].sort_values("Frame_Number")

        # Select the middle frame
        middle_frame = video_frames.iloc[len(video_frames) // 2]

        image_path = middle_frame["Image_Path"]

        image = cv2.imread(image_path)

        if image is None:
            print("Could not read:", image_path)
            continue

        # Resize while maintaining image proportions
        height, width = image.shape[:2]

        scale = min(320 / width, 210 / height)

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = cv2.resize(
            image,
            (new_width, new_height)
        )

        # Calculate position
        x = column_number * tile_width
        y = row_number * tile_height

        # Group heading
        cv2.putText(
            sheet,
            group_name,
            (x + 10, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

        # Center image in tile
        image_x = x + (tile_width - new_width) // 2
        image_y = y + 35 + (210 - new_height) // 2

        sheet[
            image_y:image_y + new_height,
            image_x:image_x + new_width
        ] = image

        # Video name
        cv2.putText(
            sheet,
            os.path.basename(video_name),
            (x + 10, y + 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1
        )

        print("Selected:", video_name)

# Save contact sheet
sheet_path = os.path.join(
    output_path,
    "contact_sheet.jpg"
)

cv2.imwrite(sheet_path, sheet)

print("\nContact sheet created successfully!")
print(sheet_path)
