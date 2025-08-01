import os
import cv2
import torch
import threading
import winsound
import smtplib
import signal
import pathlib
import atexit
from flask import Flask, render_template, Response, request
from email.mime.text import MIMEText
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Flask app setup
app = Flask(__name__)

# Fire detection Haar cascade
fire_cascade = cv2.CascadeClassifier('fire_detection.xml')

# Flag to prevent multiple emails
runOnce = False

# ======================= CAMERA SETUP =========================

def get_available_camera_index(max_index=5):
    for index in range(max_index):
        cap = cv2.VideoCapture(index)
        if cap.read()[0]:
            cap.release()
            print(f"Camera found at index {index}")
            return index
        cap.release()
    print("❌ No camera available.")
    return -1

camera_index = get_available_camera_index()
if camera_index == -1:
    raise RuntimeError("No webcam found.")
camera = cv2.VideoCapture(camera_index)

# Cleanup on exit
@atexit.register
def cleanup():
    camera.release()
    cv2.destroyAllWindows()
    print("Camera released and windows destroyed.")

# ======================= MODEL LOADING =========================

# Monkey patch to support Windows for custom weights
orig_posixpath_new = pathlib.PosixPath.__new__
def posixpath_new(cls, *args, **kwargs):
    from pathlib import WindowsPath
    return WindowsPath(*args, **kwargs)
pathlib.PosixPath.__new__ = posixpath_new

# Load YOLOv5 custom model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='weights/best.pt', force_reload=True)

# Restore original Pathlib patch
pathlib.PosixPath.__new__ = orig_posixpath_new

# ======================= ALERT FUNCTIONS =========================

def play_alarm():
    try:
        sound_path = os.path.join(os.path.dirname(__file__), 'fire_Alarm.wav')
        if not os.path.isfile(sound_path):
            print(" Alarm file not found:", sound_path)
            return

        print(" Playing alarm sound...")
        winsound.PlaySound(sound_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception as e:
        print(f" Error playing alarm: {e}")


def send_email_alert():
    try:
        sender = os.getenv("SENDER_EMAIL")
        password = os.getenv("SENDER_PASSWORD")
        recipient = "panduprabhat@gmail.com"

        if not sender or not password:
            print("Missing email credentials in .env.")
            return

        msg = MIMEText(" Warning: Fire accident has been reported!")
        msg['Subject'] = "Fire Alert"
        msg['From'] = sender
        msg['To'] = recipient

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender, password)
        server.sendmail(sender, recipient, msg.as_string())
        server.quit()
        print(f"Email sent to {recipient}")
    except Exception as e:
        print(f"Error sending email: {e}")

# ======================= FRAME GENERATOR =========================

def generate_frames():
    global runOnce
    while True:
        success, frame = camera.read()
        if not success:
            break

        # Detect fire first (in grayscale)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fires = fire_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        fire_detected = False
        for (x, y, w, h) in fires:
            fire_detected = True
            cv2.rectangle(frame, (x - 10, y - 10), (x + w + 10, y + h + 10), (0, 0, 255), 2)
            cv2.putText(frame, "FIRE", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # If fire detected, trigger alarm and email
        if fire_detected:
            print(" Fire detected!")

            # Play alarm
            threading.Thread(target=play_alarm).start()

            # Send email only once
            if not runOnce:
                threading.Thread(target=send_email_alert).start()
                runOnce = True
            else:
                print("Email already sent.")
        else:
            runOnce = False  # Reset if no fire is seen

        # Detect objects using YOLOv5
        results = model(frame)
        frame = results.render()[0]  # This modifies the frame in place with object labels

        # Encode the final frame with both overlays
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# ======================= ROUTES =========================

@app.route('/')
def index():
    return render_template('webcam.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/image')
def image():
    return render_template('image.html')

@app.route('/video')
def video():
    return render_template('video.html')

@app.route('/shutdown')
def shutdown():
    shutdown_func = request.environ.get('werkzeug.server.shutdown')
    if shutdown_func:
        print(" Server shutting down...")
        shutdown_func()
        return "Server shutting down..."
    else:
        print(" Not running with Werkzeug. Forcing shutdown.")
        os.kill(os.getpid(), signal.SIGINT)
        return "Forced shutdown."

# ======================= MAIN =========================

if __name__ == '__main__':
    app.run(debug=True)
