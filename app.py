"""
SkinSight — Flask Backend
Users never see or touch the HF token — it lives here on the server only.

Setup:
    1. Open .env and paste your Hugging Face token
    2. conda activate skinsight-env
    3. python app.py
    4. Open http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import requests
import os

load_dotenv()  # loads HF_TOKEN from .env

app = Flask(__name__)

HF_TOKEN   = os.getenv("HF_TOKEN", "")
HF_MODEL   = "VRJBro/skin-cancer-detection"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not HF_TOKEN or HF_TOKEN == "your_hf_token_here":
        return jsonify({"error": "Server not configured. Add HF_TOKEN to .env file."}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    image_bytes = file.read()

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": file.content_type,
    }

    try:
        response = requests.post(HF_API_URL, headers=headers, data=image_bytes, timeout=30)
        if response.status_code == 503:
            return jsonify({"error": "Model is warming up, please try again in 10 seconds"}), 503
        return jsonify(response.json()), response.status_code
    except requests.exceptions.Timeout:
        return jsonify({"error": "Request timed out — please try again"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    if not HF_TOKEN or HF_TOKEN == "your_hf_token_here":
        print("\n⚠️  WARNING: HF_TOKEN not set in .env — predictions won't work!")
        print("   Open .env and paste your Hugging Face token\n")
    else:
        print("\n✅ HF token loaded — model ready!")
    print("🔬 SkinSight running at http://localhost:5000\n")
    app.run(debug=True, port=5000)
