# prepare_dataset.py
import os
import cv2
import numpy as np
import pandas as pd

emotion_labels = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

def create_dirs(base_dir):
    for usage in ["train", "val"]:
        for emotion in emotion_labels.values():
            os.makedirs(os.path.join(base_dir, usage, emotion), exist_ok=True)

def save_images(data, base_dir):
    for idx, row in data.iterrows():
        emotion = emotion_labels[int(row['emotion'])]
        pixels = np.array(row['pixels'].split(), dtype='uint8')
        image = pixels.reshape((48, 48))
        usage = 'train' if row['Usage'] == 'Training' else 'val'

        img_path = os.path.join(base_dir, usage, emotion, f"{idx}.jpg")
        cv2.imwrite(img_path, image)

if __name__ == "__main__":
    base_dir = 'fer2013'
    df = pd.read_csv('fer2013.csv')

    create_dirs(base_dir)
    save_images(df, base_dir)

    print("✅ Dataset prepared in 'fer2013/' folder.")
