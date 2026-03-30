import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
from youtubesearchpython import VideosSearch

model = load_model('model/emotion_model.h5')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def detect_emotion(camera):
    if not camera.isOpened():
        return 'Could not access webcam'

    ret, frame = camera.read()
    if not ret:
        return 'No Face Detected'

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return 'No Face Detected'

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float") / 255.0
        roi_gray = img_to_array(roi_gray)
        roi_gray = np.expand_dims(roi_gray, axis=0)

        prediction = model.predict(roi_gray)[0]
        emotion = emotion_labels[np.argmax(prediction)]
        return emotion

    return 'No Face Detected'

def get_music_videos(emotion):
    query = f"{emotion} mood music"
    search = VideosSearch(query, limit=20)
    results = search.result()
    videos = []

    for video in results['result']:
        videos.append({
            'title': video['title'],
            'link': video['link'],
            'thumbnail': video['thumbnails'][0]['url']
        })
    return videos
