from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model once at startup
model = joblib.load("model/model.joblib")

@app.get("/health")
def health():
    return jsonify(status="ok")

@app.post("/predict")
def predict():
    data = request.get_json()

    if not data or "features" not in data:
        return jsonify(error="Missing 'features' in request body"), 400

    features = data["features"]

    if len(features) != 4:
        return jsonify(error="Iris model expects 4 features"), 400

    try:
        X = np.array(features).reshape(1, -1)
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0].tolist()
    except Exception as e:
        return jsonify(error=str(e)), 500

    return jsonify(
        prediction=int(prediction),
        probabilities=probabilities
    )

if __name__ == "__main__":
    app.run(debug=True)