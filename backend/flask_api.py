"""AgroIntel REST API – run with:  python backend/flask_api.py"""

import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import predictor  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
CORS(app)

IRRIGATION_FIELDS = ("crop", "stage", "soil", "moisture", "et0", "rain")
FERTILIZER_FIELDS = ("crop", "nitrogen", "phosphorus", "potassium")


def body(required=(), optional=()):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise predictor.InputError("Send a JSON object.")
    missing = [f for f in required if f not in data]
    if missing:
        raise predictor.InputError(f"Missing: {', '.join(missing)}.")
    return {k: v for k, v in data.items() if k in (*required, *optional)}


@app.get("/")
def home():
    return jsonify(name="AgroIntel API", version="2.0", endpoints=sorted(
        r.rule for r in app.url_map.iter_rules() if r.rule.startswith(("/predict", "/plan", "/health"))))


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict/crop")
def crop():
    data = body(predictor.CROP_FEATURES)
    return jsonify(recommendations=predictor.recommend_crop(top=3, **data), data_source="simulated training data")


@app.post("/predict/yield")
def crop_yield():
    data = body(predictor.YIELD_FEATURES, ("area_ha",))
    return jsonify(**predictor.predict_yield(**data), data_source="simulated training data")


@app.post("/plan/fertilizer")
def fertilizer():
    return jsonify(predictor.fertilizer_plan(**body(FERTILIZER_FIELDS, ("ph", "area_ha"))))


@app.post("/plan/irrigation")
def irrigation():
    return jsonify(predictor.irrigation_plan(**body(IRRIGATION_FIELDS, ("area_ha", "method"))))


@app.errorhandler(predictor.InputError)
def bad_input(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(Exception)
def server_error(error):
    app.logger.exception("Unhandled error")
    return jsonify(error="Something went wrong on the server."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
