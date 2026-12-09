
import os
import pandas as pd
import matplotlib.pyplot as plt

# Create results folder
output_folder = r"D:\Deepfake_Research\Results"
os.makedirs(output_folder, exist_ok=True)

# Experiment names
experiments = [
    "Original",
    "JPEG Q50",
    "Gaussian Blur",
    "Resize 50%"
]

# Video-level experimental results
video_results = {
    "Experiment": experiments,
    "Accuracy": [68.73, 46.53, 67.95, 69.11],
    "Precision": [69.52, 67.21, 67.19, 68.00],
    "Recall": [93.24, 36.18, 100.00, 100.00],
    "F1_Score": [79.65, 47.04, 80.38, 80.95],
    "Balanced_Accuracy": [57.57, 51.23, 53.37, 55.06],
    "ROC_AUC": [65.57, 56.89, 70.14, 69.04]
}

# Image-level experimental results
image_results = {
    "Experiment": experiments,
    "Accuracy": [63.31, 47.86, 68.48, 69.22],
    "Precision": [68.55, 68.43, 67.67, 68.81],
    "Recall": [81.46, 38.14, 99.53, 97.12],
    "F1_Score": [74.45, 48.98, 80.56, 80.55],
    "Balanced_Accuracy": [55.06, 52.27, 54.37, 56.54],
    "ROC_AUC": [60.61, 55.18, 65.53, 64.44]
}


# --------------------------------
# STEP 1: CREATE COMPARISON CSV
# --------------------------------

video_df = pd.DataFrame(video_results)
video_df["Evaluation_Level"] = "Video-level"

image_df = pd.DataFrame(image_results)
image_df["Evaluation_Level"] = "Image-level"

final_df = pd.concat(
    [image_df, video_df],
    ignore_index=True
)

csv_path = os.path.join(
    output_folder,
    "experiment_comparison.csv"
)

final_df.to_csv(csv_path, index=False)

print("Comparison CSV created successfully!")


# --------------------------------
# STEP 2: GRAPH 1
# Main Performance Metrics
# --------------------------------

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score"
]

x = range(len(experiments))
width = 0.18

plt.figure(figsize=(12, 7))

for i, metric in enumerate(metrics):

    values = video_results[metric]

    positions = [
        j + (i - 1.5) * width
        for j in x
    ]

    plt.bar(
        positions,
        values,
        width=width,
        label=metric
    )

plt.title(
    "XceptionNet Performance Under Different Image Conditions",
    fontsize=14
)

plt.xlabel("Experimental Condition")
plt.ylabel("Score (%)")

plt.xticks(list(x), experiments, rotation=15)
plt.ylim(0, 110)

plt.legend(title="Performance Metrics")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

graph1_path = os.path.join(
    output_folder,
    "video_level_comparison.png"
)

plt.savefig(graph1_path, dpi=300)
plt.close()

print("Figure 1 saved successfully!")


# --------------------------------
# STEP 3: GRAPH 2
# Robustness Metrics
# --------------------------------

metrics = [
    "Balanced_Accuracy",
    "ROC_AUC"
]

x = range(len(experiments))
width = 0.35

plt.figure(figsize=(11, 7))

for i, metric in enumerate(metrics):

    values = video_results[metric]

    positions = [
        j + (i - 0.5) * width
        for j in x
    ]

    plt.bar(
        positions,
        values,
        width=width,
        label=metric
    )

plt.title(
    "XceptionNet Robustness Metrics Comparison",
    fontsize=14
)

plt.xlabel("Experimental Condition")
plt.ylabel("Score (%)")

plt.xticks(list(x), experiments, rotation=15)
plt.ylim(0, 100)

plt.legend(title="Metrics")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

graph2_path = os.path.join(
    output_folder,
    "robustness_metrics.png"
)

plt.savefig(graph2_path, dpi=300)
plt.close()

print("Figure 2 saved successfully!")


# --------------------------------
# STEP 4: FINAL OUTPUT
# --------------------------------

print("\nAll files generated successfully!")

print("\nGenerated files:")

print(csv_path)
print(graph1_path)
print(graph2_path)
