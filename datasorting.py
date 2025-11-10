import kagglehub
import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from tqdm import tqdm


# Download latest version of dataset to be used in project
path = kagglehub.dataset_download("imsparsh/musicnet-dataset")

print("Path to dataset files:", path)

# Configuration
DATA_DIR = "path"  # change this to your MusicNet folder
OUTPUT_DIR = "processed_musicnet"
SR = 22050
N_MELS = 128
HOP_LENGTH = 512
MIN_NOTE_DURATION = 0.05

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "features"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "labels"), exist_ok=True)


def load_labels(label_path):
    """Load label CSV file and remove very short notes"""
    try:
        df = pd.read_csv(label_path, header=None)
        df.columns = ['start', 'end', 'instrument', 'note', 'measure', 'beat', 'note_value']
        df = df[df['end'] - df['start'] > MIN_NOTE_DURATION]
        return df
    except Exception as e:
        print(f"Error loading {label_path}: {e}")
        return pd.DataFrame()


def extract_features(audio_path):
    """Extract Mel Spectrogram from audio"""
    try:
        y, sr = librosa.load(audio_path, sr=SR)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_db, sr
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None, None


def align_labels_to_frames(labels_df, n_frames, sr, hop_length):
    """Align note labels to Mel spectrogram frames"""
    frame_times = np.arange(n_frames) * hop_length / sr
    note_labels = np.zeros((n_frames,), dtype=np.int16)

    for _, row in labels_df.iterrows():
        start_idx = int(row['start'] * sr / hop_length)
        end_idx = int(row['end'] * sr / hop_length)
        note = int(row['note'])
        note_labels[start_idx:end_idx] = note

    return note_labels


def preprocess_musicnet(data_dir=DATA_DIR):
    wav_files = [f for f in os.listdir(data_dir) if f.endswith('.wav')]
    print(f"Found {len(wav_files)} audio files in {data_dir}")

    for wav_file in tqdm(wav_files, desc="Processing"):
        file_id = os.path.splitext(wav_file)[0]
        audio_path = os.path.join(data_dir, wav_file)
        label_path = os.path.join(data_dir, f"{file_id}_labels.csv")

        if not os.path.exists(label_path):
            print(f"Skipping {file_id} (no label file)")
            continue

        labels_df = load_labels(label_path)
        if labels_df.empty:
            print(f"Skipping {file_id} (no valid labels)")
            continue

        mel_db, sr = extract_features(audio_path)
        if mel_db is None:
            continue

        n_frames = mel_db.shape[1]
        frame_labels = align_labels_to_frames(labels_df, n_frames, sr, HOP_LENGTH)

        np.save(os.path.join(OUTPUT_DIR, "features", f"{file_id}_mel.npy"), mel_db)
        np.save(os.path.join(OUTPUT_DIR, "labels", f"{file_id}_labels.npy"), frame_labels)

    print("Preprocessing complete.")
    print(f"Features saved in: {os.path.join(OUTPUT_DIR, 'features')}")
    print(f"Labels saved in: {os.path.join(OUTPUT_DIR, 'labels')}")


if __name__ == "__main__":
    preprocess_musicnet()
