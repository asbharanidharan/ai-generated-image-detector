from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
from model import process_image_with_autoencoder

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files['image']
    image_data = np.frombuffer(file.read(), np.uint8)

    # Read image in grayscale (because autoencoder is grayscale)
    img = cv2.imdecode(image_data, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return jsonify({"error": "Invalid image file"})

    # Process through autoencoder
    reconstructed_img, mse = process_image_with_autoencoder(img)

    # Convert reconstructed image to Base64
    reconstructed_uint8 = (reconstructed_img * 255).astype(np.uint8)
    reconstructed_uint8 = cv2.cvtColor(reconstructed_uint8, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.png', reconstructed_uint8)
    reconstructed_base64 = base64.b64encode(buffer).decode('utf-8')

    # Decide real or fake
    threshold = 0.01
    label = "AI-Generated ❌" if mse > threshold else "Real Image ✅"

    return jsonify({
        "reconstructed_image": reconstructed_base64,
        "label": label,
        "mse": round(float(mse), 6)
    })


if __name__ == "__main__":
    app.run(debug=True)
