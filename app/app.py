from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
from pathlib import Path

app = Flask(__name__)

# Load model
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "crop_model.pkl"
model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            values = []
            for col in FEATURE_COLUMNS:
                v = float(request.form[col])
                values.append(v)
            arr = np.array([values])
            pred = model.predict(arr)[0]
            prediction = pred
        except Exception as e:
            error = str(e)

    return render_template("index.html",
                           features=FEATURE_COLUMNS,
                           prediction=prediction,
                           error=error)

# Optional: JSON API (for future JS frontend)
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json or {}
    try:
        values = [float(data[col]) for col in FEATURE_COLUMNS]
    except Exception as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    arr = np.array([values])
    pred = model.predict(arr)[0]
    return jsonify({"crop": pred})

if __name__ == "__main__":
    app.run(debug=True)
