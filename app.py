from flask import Flask, render_template, Response, request
import cv2
from emotion_detector import detect_emotion, get_music_videos

app = Flask(__name__)
camera = cv2.VideoCapture(0)  # Open webcam once globally

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/', methods=['GET', 'POST'])
def index():
    emotion = None
    videos = []
    if request.method == 'POST':
        emotion = detect_emotion(camera)  # Pass global camera
        if emotion not in ['No Face Detected', 'Could not access webcam']:
            videos = get_music_videos(emotion)
    return render_template('index.html', emotion=emotion, videos=videos)

if __name__ == '__main__':
    app.run(debug=True)
