
import sys
import os
import cv2
import torch
import pandas as pd

from PIL import Image
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix
)

# DeepfakeBench paths
sys.path.insert(0, r"D:\Deepfake_Research\DeepfakeBench\training")
sys.path.insert(0, r"D:\Deepfake_Research\DeepfakeBench")

from training.networks.xception import Xception


# Use CPU
device = torch.device("cpu")
torch.set_num_threads(4)

# Model configuration
config = {
    "num_classes": 2,
    "mode": "original",
    "inc": 3,
    "dropout": False
}

# Load Xception model
model = Xception(config)

checkpoint_path = r"D:\Deepfake_Research\models\xception_best.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model_weights = {}

for key, value in checkpoint.items():
    if key.startswith("backbone."):
        new_key = key.replace("backbone.", "", 1)
        model_weights[new_key] = value

model.load_state_dict(model_weights, strict=True)

model.to(device)
model.eval()

print("Xception model loaded successfully!")


# Image transformation
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# Apply resizing and preprocess
def preprocess_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Could not read image: " + image_path)

    # Get original dimensions
    height, width = img.shape[:2]

    # Downscale image to 50%
    small_width = max(1, int(width * 0.5))
    small_height = max(1, int(height * 0.5))

    small_img = cv2.resize(
        img,
        (small_width, small_height),
        interpolation=cv2.INTER_AREA
    )

    # Resize back to original dimensions
    img = cv2.resize(
        small_img,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to 256 x 256
    img = cv2.resize(
        img,
        (256, 256),
        interpolation=cv2.INTER_CUBIC
    )

    image = Image.fromarray(img)

    image_tensor = transform(image)

    return image_tensor.unsqueeze(0)


# Read test manifest
manifest_path = (
    r"D:\Deepfake_Research\Face_Cropped_Dataset"
    r"\final_crop_manifest.csv"
)

df = pd.read_csv(manifest_path)

test_df = df[df["Split"] == "test"].copy()

print("Test images:", len(test_df))
print("Image resizing: 50% downscale and restore")


# Store predictions
results = []

total = len(test_df)

for index, row in enumerate(test_df.itertuples(index=False), start=1):

    image_path = row.Cropped_Image
    dataset_label = int(row.Label)

    try:

        image_tensor = preprocess_image(image_path)

        with torch.inference_mode():

            output, features = model(image_tensor.to(device))

            probabilities = torch.softmax(output, dim=1)

            real_probability = probabilities[0][0].item()
            fake_probability = probabilities[0][1].item()

        # Dataset: 1 = real, 0 = fake
        # Model: 0 = real, 1 = fake

        true_label = 0 if dataset_label == 1 else 1

        predicted_label = (
            1 if fake_probability >= 0.5 else 0
        )

        results.append({
            "Cropped_Image": image_path,
            "Original_Image": row.Original_Image,
            "Label": dataset_label,
            "True_Model_Label": true_label,
            "Predicted_Label": predicted_label,
            "Real_Probability": real_probability,
            "Fake_Probability": fake_probability,
            "Detector": row.Detector
        })

    except Exception as error:

        print("\nError:", image_path)
        print(error)

    if index % 100 == 0 or index == total:
        print("Processed:", index, "/", total)


# Save image predictions
results_df = pd.DataFrame(results)

output_folder = r"D:\Deepfake_Research\Results"

os.makedirs(output_folder, exist_ok=True)

results_df.to_csv(
    os.path.join(output_folder, "xception_resize_50_images.csv"),
    index=False
)


# Image-level metrics
y_true = results_df["True_Model_Label"]
y_pred = results_df["Predicted_Label"]
y_score = results_df["Fake_Probability"]

print("\n========== RESIZE IMAGE-LEVEL RESULTS ==========")

print("Evaluated images:", len(results_df))
print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 4))
print("F1-score:", round(f1_score(y_true, y_pred, zero_division=0), 4))
print("Balanced accuracy:", round(balanced_accuracy_score(y_true, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_true, y_score), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))


# Aggregate predictions by source video
results_df["Video_Path"] = results_df["Original_Image"].apply(
    lambda path: os.path.dirname(path)
)

video_results = results_df.groupby("Video_Path").agg(
    True_Label=("True_Model_Label", "first"),
    Fake_Probability=("Fake_Probability", "mean"),
    Frame_Count=("Fake_Probability", "count")
).reset_index()

video_results["Predicted_Label"] = (
    video_results["Fake_Probability"] >= 0.5
).astype(int)


# Save video predictions
video_results.to_csv(
    os.path.join(output_folder, "xception_resize_50_videos.csv"),
    index=False
)


# Video-level metrics
video_true = video_results["True_Label"]
video_pred = video_results["Predicted_Label"]
video_score = video_results["Fake_Probability"]

print("\n========== RESIZE VIDEO-LEVEL RESULTS ==========")

print("Evaluated videos:", len(video_results))
print("Accuracy:", round(accuracy_score(video_true, video_pred), 4))
print("Precision:", round(precision_score(video_true, video_pred, zero_division=0), 4))
print("Recall:", round(recall_score(video_true, video_pred, zero_division=0), 4))
print("F1-score:", round(f1_score(video_true, video_pred, zero_division=0), 4))
print("Balanced accuracy:", round(balanced_accuracy_score(video_true, video_pred), 4))
print("ROC-AUC:", round(roc_auc_score(video_true, video_score), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(video_true, video_pred))

print("\nImage resizing experiment completed!")
