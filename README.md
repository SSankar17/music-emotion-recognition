# Music Emotion Recognition Using Deep Learning

## Project Overview

This project uses a Convolutional Neural Network (CNN) to predict the emotional characteristics of music from audio recordings. Using the DEAM (Database for Emotional Analysis of Music) dataset, the model predicts two continuous emotion dimensions: **valence** and **arousal**.

- **Valence:** Measures how positive or negative a song sounds.
- **Arousal:** Measures how calm or energetic a song sounds.

The goal is to explore how deep learning can identify emotional patterns in music using audio features.

## Dataset

This project uses the DEAM (MediaEval Database for Emotional Analysis of Music) dataset, which contains music recordings and corresponding human-annotated emotion ratings.

Audio recordings were:
- Converted to mono
- Resampled to 22,050 Hz
- Standardized to 45-second clips
- Converted into 128-band mel spectrograms
- Normalized before being used as CNN inputs

**Note:** The original DEAM dataset and processed spectrograms are not included in this repository due to size constraints. 

## Model Architecture

A CNN implemented in PyTorch takes mel spectrograms as input and predicts valence and arousal simultaneously.

The architecture includes:
- Three convolutional layers.
- Batch normalization and ReLU activation.
- Max pooling and average pooling.
- Fully connected regression layers.
- Dropout for regularization.

Two experiments were conducted to evaluate the effect of regularization:

| Experiment | Dropout | Weight Decay |
|---|---:|---:|
| Experiment 1 | 0.3 | 0.0001 |
| Experiment 2 | 0.5 | 0.001 |

Experiment 1 achieved the stronger overall test performance and was selected as the final model.

## Results

### Experiment 1 — Test Performance

| Metric | Valence | Arousal |
|---|---:|---:|
| MSE | 0.7341 | 0.7910 |
| MAE | 0.6879 | 0.6805 |
| RMSE | 0.8568 | 0.8894 |
| R² | 0.4746 | 0.5128 |

The model learned meaningful relationships between audio features and emotional ratings, improving over a baseline that predicts the mean training value.

## Streamlit Web Application

This project includes an interactive Streamlit application that allows users to upload their own audio files and receive music emotion predictions.

### Features

- Upload an audio file in MP3, WAV, OGG, or FLAC format
- Generate valence and arousal predictions using the trained CNN
- View the predicted emotional dimensions
- Visualize the uploaded audio as a mel spectrogram

### How to Run the Streamlit App to Test the Model

**1. Clone the repository**

Open Terminal and run:

```bash
git clone https://github.com/SSankar17/music-emotion-recognition.git
cd music-emotion-recognition
```

**2. Install dependencies**

This project uses `uv` for Python environment and dependency management.

If you do not already have `uv` installed, follow the instructions at https://docs.astral.sh/uv/getting-started/installation/.

Then run:

```bash
uv sync
```

This creates the project environment and installs the required dependencies.

**3. Launch the Streamlit application**

Run:

```bash
uv run streamlit run app/app.py
```

**4. Open the application**

Streamlit should automatically open the application in your browser.

If it does not, navigate to:

http://localhost:8501

**5. Upload an audio file**

**I recommend downloading an mp3 from the internet to test this model.**

- Click the file uploader.
- Select an MP3, WAV, OGG, or FLAC audio file.
- Wait for the model to process the audio.
- View the predicted valence and arousal scores and mel spectrogram.

The application uses the trained Experiment 1 model stored in `models/best_music_emotion_cnn.pth`.

## Project Structure

```text
music-emotion-recognition/
│
├── app/
│   └── app.py
│
├── models/
│   ├── best_music_emotion_cnn.pth
│   └── best_music_emotion_cnn_attempt2.pth
│
├── notebooks/
│   └── data_exploration.ipynb
│
├── src/
│   └── project/
│
├── results/
│
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```
I have not included my `data` and `Music Clips` folders that contain raw + processed audio data and short recordings of popular songs from the internet that I used to test my model, respectively.

## Technologies Used

- Python
- PyTorch
- Librosa
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit

## Author
Sanjana Sankar