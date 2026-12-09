
import sys
import torch

sys.path.insert(0, r"D:\Deepfake_Research\DeepfakeBench\training")

from networks.xception import Xception

# Load the model configuration
config = {
    "num_classes": 2,
    "mode": "original",
    "inc": 3,
    "dropout": False
}

# Create the Xception model
model = Xception(config)

# Load the downloaded checkpoint
checkpoint = torch.load(
    r"D:\Deepfake_Research\models\xception_best.pth",
    map_location="cpu",
    weights_only=True
)

# Add the detector's backbone prefix
expected = {
    "backbone." + name: value
    for name, value in model.state_dict().items()
}

# Compare parameter names
missing = set(expected.keys()) - set(checkpoint.keys())
unexpected = set(checkpoint.keys()) - set(expected.keys())

# Compare parameter shapes
shape_errors = []

for name in expected:
    if name in checkpoint:
        if expected[name].shape != checkpoint[name].shape:
            shape_errors.append(name)

print("Expected parameters:", len(expected))
print("Checkpoint parameters:", len(checkpoint))
print("Missing parameters:", len(missing))
print("Unexpected parameters:", len(unexpected))
print("Shape mismatches:", len(shape_errors))

if len(missing) == 0 and len(unexpected) == 0 and len(shape_errors) == 0:
    print("\nSUCCESS: All checkpoint parameters match!")
else:
    print("\nCHECK REQUIRED")
    print("Missing:", missing)
    print("Unexpected:", unexpected)
    print("Shape errors:", shape_errors)
