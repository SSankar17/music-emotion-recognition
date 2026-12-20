
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np
import matplotlib.pyplot as plt
import tempfile
from pathlib import Path


# --------------------------------------------------
# 1. App configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Music Emotion Predictor",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 Music Emotion Predictor")

st.write(
    "Upload a song and let a deep learning model predict "
    "its emotional characteristics."
)

st.markdown(
    """
    - **Valence:** How positive or negative the music sounds.
    - **Arousal:** How calm or energetic the music sounds.
    """
)


# --------------------------------------------------
# 2. Model architecture
# --------------------------------------------------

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
        x = self.regressor(x)
        return x


# --------------------------------------------------
# 3. Load trained model
# --------------------------------------------------

device = torch.device("cpu")

model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "best_music_emotion_cnn.pth"
)

@st.cache_resource
def load_model():

    model = MusicEmotionCNN().to(device)

    model.load_state_dict(
        torch.load(model_path, map_location=device)
    )

    model.eval()

    return model


model = load_model()


# --------------------------------------------------
# 4. Audio preprocessing
# --------------------------------------------------

def preprocess_audio(file_path):

    target_sr = 22050
    duration = 45
    samples = target_sr * duration

    # Load audio as mono at 22050 Hz
    y, sr = librosa.load(
        file_path,
        sr=target_sr,
        mono=True
    )

    # Center crop or pad to 45 seconds
    if len(y) > samples:
        start = (len(y) - samples) // 2
        y = y[start:start + samples]

    else:
        y = np.pad(
            y,
            (0, samples - len(y))
        )

    # Generate mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=target_sr,
        n_fft=2048,
        hop_length=512,
        n_mels=128
    )

    # Convert to decibels
    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # Normalize to [0, 1]
    mel_db = np.clip(mel_db, -80, 0)
    mel_db = (mel_db + 80) / 80

    # Convert to PyTorch tensor
    spectrogram = torch.tensor(
        mel_db,
        dtype=torch.float32
    )

    # Add batch and channel dimensions
    spectrogram = spectrogram.unsqueeze(0).unsqueeze(0)

    # Resize to the model's expected dimensions
    spectrogram = F.interpolate(
        spectrogram,
        size=(128, 484),
        mode="bilinear",
        align_corners=False
    )

    return spectrogram, mel_db


# --------------------------------------------------
# 5. Upload audio
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an audio file",
    type=["mp3", "wav", "ogg", "flac"]
)


# --------------------------------------------------
# 6. Make predictions
# --------------------------------------------------

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Predict Music Emotion"):

        with st.spinner("Analyzing your music..."):

            suffix = Path(uploaded_file.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = Path(temp_file.name)

            try:

                spectrogram, mel_db = preprocess_audio(temp_path)

                with torch.no_grad():
                    prediction = model(spectrogram)

                # Convert predictions back to DEAM scale
                label_mean = np.array([
                    4.918771,
                    4.8341794
                ])

                label_std = np.array([
                    1.1670604,
                    1.2999794
                ])

                prediction = prediction.numpy()[0]

                prediction = (
                    prediction * label_std + label_mean
                )

                valence = float(np.clip(prediction[0], 1, 9))
                arousal = float(np.clip(prediction[1], 1, 9))

            finally:
                temp_path.unlink(missing_ok=True)

        st.success("Prediction complete!")

        st.subheader("Predicted Music Emotions")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Valence",
                f"{valence:.2f} / 9"
            )

            if valence >= 5:
                st.write("😊 More positive")
            else:
                st.write("😔 More negative")

        with col2:
            st.metric(
                "Arousal",
                f"{arousal:.2f} / 9"
            )

            if arousal >= 5:
                st.write("⚡ More energetic")
            else:
                st.write("😌 More calming")

        st.divider()

        # Visualize the mel spectrogram
        st.subheader("Mel Spectrogram")

        fig, ax = plt.subplots(figsize=(10, 4))

        image = ax.imshow(
            mel_db,
            aspect="auto",
            origin="lower",
            cmap="magma"
        )

        ax.set_xlabel("Time Frames")
        ax.set_ylabel("Mel Frequency Bands")
        ax.set_title("Uploaded Song's Mel Spectrogram")

        fig.colorbar(image, ax=ax, label="Decibels")

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Predictions are continuous estimates on the "
            "DEAM 1–9 emotion scale, not probabilities."
        )
