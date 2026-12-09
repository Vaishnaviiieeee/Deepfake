Evaluating the Robustness of a Pretrained Deepfake Image Detection Model Under Real-World Conditions

Code, manifests and result files for the research paper of the same name.

Authors: Vaishnavi Sonawane, Vedanti Pawar, Ajay Vyavhare, Yadnesh Shinde
Programme: MCA, IMCC, Pune (Academic Year 2026–2027)

Overview

This project measures how three common image changes affect one released, pretrained XceptionNet deepfake detector. The detector is evaluated on face crops taken from the official test set of Celeb-DF v2 under four conditions:

Condition	Description
Original	Face crops without any extra transformation (baseline)
JPEG Q50	JPEG compression at quality 50
Gaussian blur	5 × 5 kernel, sigma = 1.0
Resize 50%	Downscale to 50% (area interpolation), then restore (bicubic)

No model training or fine-tuning was performed. The checkpoint is used exactly as released.

Key facts
Dataset: Celeb-DF v2, 6,529 videos (590 Celeb-real, 300 YouTube-real, 5,639 Celeb-synthesis)
Official test list: 518 videos (178 real, 340 fake) → 2,589 accepted face crops
Frames: 5 per video at about 10%, 30%, 50%, 70% and 90% of the duration
Frame extraction: 32,640 frames from 6,528 videos. Celeb-real/id27_0005.mp4 has only one readable frame, so it was skipped and produced no frames (it is in the training split and does not affect the test set).
Face crops: 32,634 accepted (YuNet 32,602 + MediaPipe recovery 32)
Preprocessing: BGR→RGB, resize to 256 × 256 (bicubic), normalise with mean = std = 0.5
Threshold 0.5; positive class = fake
Video-level score = mean fake probability over the available crops of a video
Metrics: accuracy, precision, recall, F1, balanced accuracy, ROC-AUC
Results (video level, 518 test videos, values in %)
Condition	Accuracy	Precision	Recall	F1	Balanced acc.	ROC-AUC
Original	68.73	69.52	93.24	79.65	57.57	65.57
JPEG Q50	46.53	67.21	36.18	47.04	51.23	56.89
Gaussian blur	67.95	67.19	100.00	80.38	53.37	70.14
Resize 50%	69.11	68.00	100.00	80.95	55.06	69.04

Image-level results and all predictions are in Results/. These findings apply only to this checkpoint, this dataset and these three transformations.

Repository structure
text
.
├── pipeline/       dataset split, frame extraction, face cropping, recovery, final manifest
├── evaluation/     evaluate_xception / _jpeg / _blur / _resize, create_comparison_graphs
├── validation/     test-list, checkpoint, image and manifest checks, dataset summary
├── scratch/        exploratory and debugging scripts (not needed to reproduce results)
├── manifests/      final_crop_manifest.csv, frame_manifest.csv
├── Results/        prediction CSVs, comparison table, figures
├── models/         YuNet (.onnx) and MediaPipe BlazeFace (.tflite) face detectors
├── dataset_split.csv
├── dataset_validation_report.csv
├── test_list_verification.csv
├── requirements.txt
└── LICENSE
Not included (get them yourself)
Celeb-DF v2 dataset. Request access from the dataset authors (Li et al., 2020) and follow their terms of use. Videos, frames and face crops are not redistributed here.
Xception checkpoint. Download the released checkpoint from DeepfakeBench and place it at models/xception_best.pth. Clone DeepfakeBench next to this project; the evaluation scripts import its Xception network.
How to reproduce
Create an environment and install the packages: pip install -r requirements.txt
Obtain the dataset and the checkpoint (see above).
Edit the paths. The scripts use absolute paths from the original machine, for example D:\Deepfake_Research\.... Replace them with your own locations, or recreate that folder layout.
Run in this order:
pipeline/create_dataset_split.py
pipeline/extract_all_frames.py
pipeline/crop_all_faces.py
pipeline/recover_missed_faces.py, then pipeline/filter_recovery_report.py
pipeline/create_final_crop_manifest.py
evaluation/evaluate_xception.py, evaluate_jpeg.py, evaluate_blur.py, evaluate_resize.py
evaluation/create_comparison_graphs.py

CPU inference was used. The CSVs in manifests/ contain absolute paths from the original machine; adjust them when running elsewhere.

Limitations
One pretrained architecture and one checkpoint were evaluated.
Only Celeb-DF v2 was used; no cross-dataset experiment was run.
The split is at video level, but identity-independent separation is not guaranteed.
The checkpoint's training history was not independently verified.
Only three transformations at one setting each were tested.
Citation

If you use this work, please cite the paper (details to be added after publication) and the original dataset and benchmark papers: Li et al. (2020) for Celeb-DF, Yan et al. (2023) for DeepfakeBench, and Chollet (2017) for Xception.

License

Code is released under the MIT License (see LICENSE). The dataset and checkpoint remain under their own licences and terms.