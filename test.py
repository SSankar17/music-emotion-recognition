
import torch
import torch.nn as nn
from pathlib import Path


# Define the CNN architecture
class MusicEmotionCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.AvgPool2d(kernel_size=(8, 15))
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.regressor(x)


# Load the trained model
device = torch.device("cpu")

model_path = (
    Path(__file__).resolve().parent
    / "models"
    / "best_music_emotion_cnn.pth"
)

model = MusicEmotionCNN().to(device)

model.load_state_dict(
    torch.load(model_path, map_location=device)
)

model.eval()


# Create a sample spectrogram
sample_input = torch.randn(1, 1, 128, 484).to(device)


# Test the model
with torch.no_grad():
    predictions = model(sample_input)

# Check the output
assert predictions.shape == (1, 2)
assert torch.isfinite(predictions).all()

print("Model loaded successfully!")
print("Input shape:", sample_input.shape)
print("Prediction shape:", predictions.shape)
print("Model test passed!")
