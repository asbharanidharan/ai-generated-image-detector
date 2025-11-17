import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load autoencoder
try:
    autoencoder = load_model("autoencoder_model.h5", compile=False)
except Exception as e:
    print(f"Error loading autoencoder_model.h5: {e}")
    autoencoder = None

IMG_SIZE = (128, 128)

def process_image_with_autoencoder(img_grayscale):
    if autoencoder is None:
        raise RuntimeError("Autoencoder model failed to load.")

    # Resize to model input size (64x64)
    img_resized = cv2.resize(img_grayscale, (64, 64))

    # Convert grayscale → RGB (duplicate channels)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)

    # Normalize
    img_rgb = img_rgb.astype("float32") / 255.0

    # Add batch dimension: (64,64,3) → (1,64,64,3)
    input_tensor = np.expand_dims(img_rgb, axis=0)

    # Predict
    reconstructed_tensor = autoencoder.predict(input_tensor)

    # Compute MSE
    mse = np.mean(np.square(input_tensor - reconstructed_tensor))

    # Remove batch dimension for display
    reconstructed_img = reconstructed_tensor[0]

    return reconstructed_img, mse

