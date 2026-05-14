# app.py
import os
import base64
import datetime
from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import cv2

from agents.vision_agent import VisionAgent
from agents.prediction_agent import PredictionAgent
from agents.explanation_agent import ExplanationAgent
from agents.action_agent import ActionAgent
from database import insert_result, get_all_results, get_result_by_id, clear_all_results, get_dashboard_stats

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXT = {'png', 'jpg', 'jpeg', 'bmp'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = 'ifish_secret_2024'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024

# ── Agents ──────────────────────────────────────────────────────
vision_agent      = VisionAgent()
explanation_agent = ExplanationAgent()
action_agent      = ActionAgent()

prediction_agent = None
try:
    prediction_agent = PredictionAgent('model/fish_model.h5')
    print("[INFO] Model loaded successfully.")
except Exception as e:
    print(f"[WARNING] Model not loaded: {e}")

# ── Helpers ──────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

def error_page(message):
    return render_template('error.html', message=message)

# ── Routes ───────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    mode = request.form.get('mode', 'image')
    saved_path = None
    timestamp  = datetime.datetime.now().strftime('%Y%m%d%H%M%S')

    # ── A. Get image ─────────────────────────────────────────────
    if mode == 'image':
        if 'image' not in request.files:
            return error_page("No file was uploaded. Please select an image.")
        file = request.files['image']
        if file.filename == '':
            return error_page("No file selected. Please choose a fish image.")
        if not allowed_file(file.filename):
            return error_page("Invalid file type. Please upload PNG, JPG, JPEG, or BMP.")
        fname = secure_filename(f"{timestamp}_{file.filename}")
        saved_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
        file.save(saved_path)

    elif mode == 'camera':
        # Camera data comes as base64 data URL from JS
        camera_data = request.form.get('camera_data', '')
        if not camera_data or ',' not in camera_data:
            # Fallback: try OpenCV camera
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                return error_page("Cannot access camera. Please use Upload mode instead.")
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                return error_page("Could not capture from camera. Please try again.")
            fname = secure_filename(f"{timestamp}_capture.jpg")
            saved_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
            cv2.imwrite(saved_path, frame)
        else:
            # Decode base64 from browser
            header, b64data = camera_data.split(',', 1)
            img_bytes = base64.b64decode(b64data)
            fname = secure_filename(f"{timestamp}_capture.jpg")
            saved_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
            with open(saved_path, 'wb') as f:
                f.write(img_bytes)
    else:
        return error_page("Invalid mode.")

    # ── B. Fish verification ──────────────────────────────────────
    detected, msg = vision_agent.detect_fish(saved_path)
    if not detected:
        if os.path.exists(saved_path):
            os.remove(saved_path)
        return error_page(msg)

    # ── C. Prediction ─────────────────────────────────────────────
    if prediction_agent is None:
        if os.path.exists(saved_path):
            os.remove(saved_path)
        return error_page("Model not found. Please run train_model.py first to train the model.")

    status, confidence = prediction_agent.predict(saved_path)
    lifespan = "5–8 years" if status == "Healthy" else "1–4 years"

    # ── D. Explanation + Recommendations ─────────────────────────
    explanation, disease = explanation_agent.detect_disease(saved_path, status)
    recommendations = action_agent.recommendations(status, disease)

    feeding   = recommendations.get('feeding', '')
    treatment = recommendations.get('treatment', '')
    medical   = recommendations.get('medical', '')

    # ── E. Save to DB ─────────────────────────────────────────────
    insert_result(
        image_path=saved_path,
        status=status,
        disease=disease,
        explanation=explanation,
        feeding=feeding,
        treatment=treatment,
        medical=medical,
        lifespan=lifespan
    )

    # ── F. Render ─────────────────────────────────────────────────
    return render_template(
        'result.html',
        image_path=saved_path,
        status=status,
        confidence=round(confidence * 100, 1),
        lifespan=lifespan,
        disease=disease,
        explanation=explanation,
        feeding=feeding,
        treatment=treatment,
        medical=medical
    )


@app.route('/history')
def history():
    records = get_all_results()
    return render_template('history.html', records=records)


@app.route('/history/<int:record_id>')
def history_detail(record_id):
    """Returns JSON for modal popup."""
    record = get_result_by_id(record_id)
    if not record:
        return jsonify({'error': 'Not found'}), 404
    return jsonify({
        'id':          record.id,
        'image_path':  record.image_path,
        'status':      record.status,
        'disease':     record.disease,
        'explanation': record.explanation,
        'lifespan':    record.lifespan,
        'feeding':     record.feeding,
        'timestamp':   record.timestamp.strftime('%d %b %Y, %I:%M %p') if record.timestamp else None
    })


@app.route('/history/clear')
def clear_history():
    clear_all_results()
    return redirect(url_for('history'))


@app.route('/dashboard')
def dashboard():
    stats = get_dashboard_stats()
    return render_template('dashboard.html', **stats)


if __name__ == '__main__':
    app.run(debug=True)