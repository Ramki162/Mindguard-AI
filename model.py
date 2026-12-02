from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import joblib

app = Flask(__name__)

# Load models once at startup
face_model = joblib.load("face_model.pkl")
face_scaler = joblib.load("face_scaler.pkl")
voice_model = joblib.load("voice_model.pkl")
voice_scaler = joblib.load("voice_scaler.pkl")

# Load Cascade once
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            
            # Basic Feature Extraction
            brightness = np.mean(face_roi) / 255
            eye_ratio = w / h
            mouth_ratio = np.std(face_roi) / 100 # Normalized

            features = np.array([[brightness, eye_ratio, mouth_ratio]])
            features = face_scaler.transform(features)
            prediction = face_model.predict(features)

            label = "Stress" if prediction[0] == 1 else "Normal"
            color = (0, 0, 255) if label == "Stress" else (0, 255, 0)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"State: {label}", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# NEW: Route to handle audio data from the frontend
@app.route('/process_audio', methods=['POST'])
def process_audio():
    # In a real hackathon, you'd receive a blob here. 
    # For prototype, we simulate a response.
    data = request.get_json()
    volume = data.get('volume', 0)
    
    # Simple logic: If volume is very high, flag as stress
    # You can integrate your voice_model.predict() here
    status = "Normal"
    if volume > 0.5: status = "Stressed (High Pitch)"
    
    return jsonify({"status": status})

if __name__ == "__main__":
    app.run(debug=True)