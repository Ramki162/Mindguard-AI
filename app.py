from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import joblib

app = Flask(__name__)

# Load models with safety check
try:
    face_model = joblib.load("face_model.pkl")
    face_scaler = joblib.load("face_scaler.pkl")
    voice_model = joblib.load("voice_model.pkl")
    voice_scaler = joblib.load("voice_scaler.pkl")
except Exception as e:
    print(f"Error: .pkl files missing. Run model.py first! {e}")

# High-Accuracy Cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Global Buffers for Accuracy
scores = {"face": 20, "audio": 20, "text": 20}
face_buffer = []

def trigger_sos_alert(score, reason):
    print(f"!!! CRITICAL EMERGENCY: {reason} !!!")
    return f"SOS DISPATCHED: Emergency services notified via simulated protocol."

def generate_frames():
    global scores, face_buffer
    camera = cv2.VideoCapture(0)
    
    while True:
        success, frame = camera.read()
        if not success: break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray) # Histogram Equalization for light accuracy
        
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        current_frame_score = 15 # Default/Idle
        
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            
            # 1. Biometric Texture Analysis (Muscle Tension)
            std_dev = np.std(roi_gray)
            
            # 2. Eye Activity Tracking (Anxiety Marker)
            eyes = eye_cascade.detectMultiScale(roi_gray)
            
            # Weighted Decision Logic
            if std_dev > 52 or (std_dev > 46 and len(eyes) < 2):
                current_frame_score = 85
                label, color = "DISTRESS DETECTED", (0, 0, 255)
            else:
                current_frame_score = 25
                label, color = "STABLE baseline", (0, 255, 0)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Accuracy Smoothing: 10-frame Moving Average
        face_buffer.append(current_frame_score)
        if len(face_buffer) > 10: face_buffer.pop(0)
        scores["face"] = np.mean(face_buffer)
            
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_fusion_score')
def get_fusion_score():
    # Multi-modal Weighting (Face is highest priority)
    usi = (scores["face"] * 0.45) + (scores["audio"] * 0.25) + (scores["text"] * 0.30)
    
    sos_msg = ""
    if usi >= 80:
        sos_msg = trigger_sos_alert(round(usi,1), "High-Risk Psychological State")
        advice = f"<b style='color:red;'>SOS ALERT:</b> {sos_msg}<br><b>Dr. Advice:</b> Emergency response initiated. Stay calm, breathe slowly."
    elif usi > 70:
        advice = "<b>CRITICAL:</b> High cumulative distress detected. <br><b>Dr. Advice:</b> Practice <b>Box Breathing</b> immediately (4-4-4-4 technique)."
    elif scores["face"] > 75:
        advice = "<b>Visual Markers:</b> Significant facial tension. <br><b>Dr. Advice:</b> Perform <b>Progressive Muscle Relaxation</b>; release jaw and neck tension."
    elif scores["audio"] > 75:
        advice = "<b>Acoustic Marker:</b> Vocal energy instability. <br><b>Dr. Advice:</b> Stimulate the <b>Vagus Nerve</b> through slow, audible humming."
    elif scores["text"] > 75:
        advice = "<b>Lexical Marker:</b> Negative cognitive distortion. <br><b>Dr. Advice:</b> Practice <b>Cognitive Reframing</b>; focus on an objective positive fact."
    else:
        advice = "<b>System Status:</b> Psychological baseline stable. <br><b>Dr. Advice:</b> Maintain healthy ergonomics and hydration."

    return jsonify({"index": round(usi, 1), "advice": advice})

@app.route('/analyze_audio', methods=['POST'])
def analyze_audio():
    level = request.json.get('level', 0)
    scores["audio"] = 80 if level > 0.48 else 20
    return jsonify({"status": "success"})

@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    text = request.json.get('text', '').lower()
    # High-Risk Keyword Weighting
    if any(w in text for w in ['die', 'end', 'hopeless', 'suicide']):
        scores["text"] = 95 # Immediate SOS trigger
    elif any(w in text for w in ['sad', 'stress', 'low', 'kavalai', 'bad']):
        scores["text"] = 75
    else:
        scores["text"] = 20
    return jsonify({"status": "success"})

if __name__ == "__main__":
    app.run(debug=True)