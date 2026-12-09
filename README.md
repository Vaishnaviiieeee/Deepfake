\# Evaluating the Robustness of Deepfake Detection Models Under Real-World Conditions



\## Overview



This research project evaluates how image distortions affect the performance of a deepfake detection model under different image conditions.



The study uses a pretrained \*\*XceptionNet\*\* model to classify face images extracted from the \*\*Celeb-DF v2\*\* video dataset. The model is evaluated on original face crops and three modified image conditions to understand how common distortions influence its detection performance.



This project focuses on evaluating an existing pretrained model. No model training or fine-tuning was performed.



\## Research Objectives



\- Evaluate the performance of a pretrained XceptionNet deepfake detector.

\- Examine the effect of JPEG compression, Gaussian blur, and image resizing.

\- Compare classification performance across different image conditions.

\- Identify limitations in deepfake detection under modified image conditions.



\## Dataset



\*\*Celeb-DF v2\*\*



The dataset contains real and deepfake videos. Five frames were selected at evenly spaced positions from each video, and face crops were extracted for evaluation.



Dataset processing summary:



\- Total videos processed: 6,528

\- Extracted frames: 32,640

\- Final face crops: 32,634

\- Training videos: 4,809

\- Validation videos: 1,202

\- Test videos: 518



The dataset is not included in this repository. Users must obtain it separately and comply with its access and usage terms.



\## Model



\- Architecture: XceptionNet

\- Checkpoint: Released DeepfakeBench Xception checkpoint

\- Framework: PyTorch

\- Evaluation: Pretrained model inference

\- Training and fine-tuning: Not performed



The model checkpoint is not included because of its size. Refer to \[DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) for the original project and model resources.



\## Experimental Conditions



The model was evaluated under four conditions:



| Condition | Description |

|---|---|

| Original | Original face crops |

| JPEG Q50 | JPEG compression at quality 50 |

| Gaussian Blur | 5×5 kernel with sigma 1.0 |

| Resize 50% | Image dimensions reduced to 50% and restored to original dimensions |



\## Evaluation Method



The evaluation uses image-level predictions and video-level aggregated predictions.



For video-level evaluation, the mean fake probability of the available frames belonging to the same source video is used.



The reported metrics include:



\- Accuracy

\- Precision

\- Recall

\- F1-score

\- Balanced Accuracy

\- ROC-AUC



The classification threshold is 0.5, and the positive class represents fake samples.



\## Video-Level Results



| Condition | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Balanced Accuracy (%) | ROC-AUC (%) |

|---|---:|---:|---:|---:|---:|---:|

| Original | 68.73 | 69.52 | 93.24 | 79.65 | 57.57 | 65.57 |

| JPEG Q50 | 46.53 | 67.21 | 36.18 | 47.04 | 51.23 | 56.89 |

| Gaussian Blur | 67.95 | 67.19 | 100.00 | 80.38 | 53.37 | 70.14 |

| Resize 50% | 69.11 | 68.00 | 100.00 | 80.95 | 55.06 | 69.04 |



\### Initial Observations



\- JPEG compression at quality 50 resulted in a substantial reduction in accuracy and fake-class recall.

\- Gaussian blur and resizing produced 100% fake-class recall but also resulted in false positives among real samples.

\- The results indicate that the effect of image distortions differs depending on the evaluation metric.



These findings are limited to the selected dataset, model checkpoint, and experimental conditions.



\## Project Structure



```text

Deepfake\_Research/

│

├── Results/

│   ├── experiment\_comparison.csv

│   ├── robustness\_metrics.png

│   ├── video\_level\_comparison.png

│   ├── xception\_image\_predictions.csv

│   ├── xception\_video\_predictions.csv

│   └── \[other condition-specific result files]

│

├── models/

│   ├── blaze\_face\_short\_range.tflite

│   └── face\_detection\_yunet\_2023mar.onnx

│

├── \*.py

│

├── dataset\_split.csv

├── dataset\_validation\_report.csv

├── test\_list\_verification.csv

└── README.md

```



\## Technologies Used



\- Python

\- PyTorch

\- OpenCV

\- NumPy

\- Pandas

\- Scikit-learn

\- Matplotlib

\- XceptionNet



\## Important Limitations



\- Only one pretrained detection architecture was evaluated.

\- Only Celeb-DF v2 was used.

\- No model training or fine-tuning was performed.

\- No cross-dataset generalization experiment was conducted.

\- The dataset split was performed at video level; identity-independent separation is not guaranteed.

\- The provenance and original training configuration of the released checkpoint were not independently verified.

\- The experiments cover only the three selected image distortions.



\## Reproducibility Notes



The repository contains the research scripts, evaluation outputs, dataset manifests, and visualizations.



The original dataset, extracted frames, face crops, Python virtual environments, and Xception checkpoint are excluded because of their size or external access requirements.



Relative paths in the CSV files refer to the original local project structure. They may need to be adjusted when reproducing the experiments on another computer.



\## Research Status



This repository documents the implemented dataset preparation, pretrained model evaluation, image distortion experiments, and resulting analysis.



Further experiments may be considered as future work.



\---



\*\*Research Topic:\*\* Evaluating the Robustness of Deepfake Detection Models Under Real-World Conditions

