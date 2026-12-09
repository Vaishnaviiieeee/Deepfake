
import torch

checkpoint_path = r"D:\Deepfake_Research\models\xception_best.pth"

print("Loading checkpoint...")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("\nCheckpoint type:")
print(type(checkpoint))

print("\nTotal parameters:")
print(len(checkpoint))

print("\nFirst 20 parameter names and shapes:")

for i, (name, value) in enumerate(checkpoint.items()):
    if i == 20:
        break

    print(name, value.shape)

print("\nCheckpoint inspection completed.")

print("\nLast 20 parameter names and shapes:")

for name, value in list(checkpoint.items())[-20:]:
    print(name, value.shape)