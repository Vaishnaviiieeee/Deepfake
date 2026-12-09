
import os
import csv
import random

base_path = r"D:\Deepfake_Research\Dataset\Celeb_DF\Celeb-DF-v2"

test_list_path = os.path.join(
    base_path,
    "List_of_testing_videos.txt"
)

output_path = r"D:\Deepfake_Research\dataset_split.csv"

random.seed(42)

# Read official testing videos
test_videos = {}

with open(test_list_path, "r") as file:

    for line in file:

        line = line.strip()

        if line == "":
            continue

        parts = line.split(maxsplit=1)

        label = int(parts[0])
        path = parts[1].replace("\\", "/")

        test_videos[path] = label


# Collect all videos
folders = ["Celeb-real", "YouTube-real", "Celeb-synthesis"]

train_videos = []
val_videos = []
test_records = []

for folder in folders:

    folder_path = os.path.join(base_path, folder)

    for filename in os.listdir(folder_path):

        if filename.lower().endswith(".mp4"):

            relative_path = folder + "/" + filename

            if folder == "Celeb-synthesis":
                label = 0
            else:
                label = 1

            record = {
                "path": relative_path,
                "label": label
            }

            # Keep official test videos in test set
            if relative_path in test_videos:

                if test_videos[relative_path] != label:
                    print("Label mismatch:", relative_path)

                test_records.append(record)

            else:

                if label == 1:
                    train_videos.append(record)
                else:
                    val_videos.append(record)


# Separate real and fake videos
real_videos = []
fake_videos = []

for record in train_videos + val_videos:

    if record["label"] == 1:
        real_videos.append(record)
    else:
        fake_videos.append(record)


# Shuffle each class separately
random.shuffle(real_videos)
random.shuffle(fake_videos)

# Split each class into training and validation
real_train_count = round(len(real_videos) * 0.80)
fake_train_count = round(len(fake_videos) * 0.80)

training = (
    real_videos[:real_train_count]
    + fake_videos[:fake_train_count]
)

validation = (
    real_videos[real_train_count:]
    + fake_videos[fake_train_count:]
)

# Save split information
with open(output_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Video_Path", "Label", "Split"])

    for record in training:
        writer.writerow([
            record["path"],
            record["label"],
            "train"
        ])

    for record in validation:
        writer.writerow([
            record["path"],
            record["label"],
            "validation"
        ])

    for record in test_records:
        writer.writerow([
            record["path"],
            record["label"],
            "test"
        ])


print("\nDATASET SPLIT COMPLETED")
print("-----------------------")

print("Training videos:", len(training))
print("Validation videos:", len(validation))
print("Testing videos:", len(test_records))

print("Total videos:", len(training) + len(validation) + len(test_records))

print("\nSaved at:", output_path)
