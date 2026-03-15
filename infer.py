import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array, load_img


DEFAULT_MODEL_PATH = "best_model.keras"
DEFAULT_CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def load_and_preprocess_image(image_path, target_size=(224, 224)):
    image = load_img(image_path, target_size=target_size)
    image_array = img_to_array(image) / 255.0
    batch = np.expand_dims(image_array, axis=0)
    return image, batch


def predict_image(model, image_batch, threshold=0.5):
    probability = float(model.predict(image_batch, verbose=0)[0][0])
    predicted_index = 1 if probability >= threshold else 0
    confidence = probability if predicted_index == 1 else (1.0 - probability)
    return probability, predicted_index, confidence


def main():
    parser = argparse.ArgumentParser(description="Basic inference for pneumonia detection model")
    parser.add_argument("image", help="path to image")
    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    model = load_model(DEFAULT_MODEL_PATH)
    image_pil, image_batch = load_and_preprocess_image(image_path)
    probability, predicted_index, confidence = predict_image(model, image_batch)

    predicted_label = DEFAULT_CLASS_NAMES[predicted_index]
    print(f"Image: {image_path}")
    print(f"P(PNEUMONIA): {probability:.4f}")
    print(f"Prediction: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")

    plt.figure(figsize=(5, 5))
    plt.imshow(image_pil)
    plt.title(f"{predicted_label} (conf: {confidence:.2%})")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
