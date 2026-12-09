
import sys
import cv2
import torch
from PIL import Image
from torchvision import transforms

# Add DeepfakeBench paths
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

# Create Xception model
model = Xception(config)

# Load trained checkpoint
checkpoint_path = r"D:\Deepfake_Research\models\xception_best.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

# Remove the 'backbone.' prefix from checkpoint keys
model_weights = {}

for key, value in checkpoint.items():
    if key.startswith("backbone."):
        new_key = key.replace("backbone.", "", 1)
        model_weights[new_key] = value

# Load weights into model
model.load_state_dict(model_weights, strict=True)

model.to(device)
model.eval()

print("Xception model loaded successfully!")


# Image preprocessing
def preprocess_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Image could not be loaded: " + image_path)

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to 256 x 256
    img = cv2.resize(
        img,
        (256, 256),
        interpolation=cv2.INTER_CUBIC
    )

    image = Image.fromarray(img)

    # Convert to tensor and normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])

    image_tensor = transform(image)

    return image_tensor.unsqueeze(0)


# Predict an image
def predict_image(image_path):

    image_tensor = preprocess_image(image_path)

    with torch.inference_mode():
        output, features = model(image_tensor.to(device))

        probabilities = torch.softmax(output, dim=1)

        real_probability = probabilities[0][0].item()
        fake_probability = probabilities[0][1].item()

    if fake_probability > real_probability:
        prediction = "FAKE"
    else:
        prediction = "REAL"

    print("\nImage:", image_path)
    print("Prediction:", prediction)
    print("Real probability:", round(real_probability * 100, 2), "%")
    print("Fake probability:", round(fake_probability * 100, 2), "%")


# Test images
real_image = r"D:\Deepfake_Research\test_samples\real_test.png"
fake_image = r"D:\Deepfake_Research\test_samples\fake_test.png"

print("\nTesting images...")

predict_image(real_image)
predict_image(fake_image)

print("\nInference testing completed!")
