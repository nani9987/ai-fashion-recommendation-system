import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from pathlib import Path

base_model = None


class ModelUnavailable(RuntimeError):
    """Raised when pretrained ResNet50 weights cannot be loaded."""


def get_model():
    """Load ImageNet weights once, without silently using an untrained model."""
    global base_model
    if base_model is not None:
        return base_model

    try:
        base_model = ResNet50(
            weights="imagenet",
            include_top=False,
            pooling="avg",
        )
        return base_model
    except Exception as error:
        raise ModelUnavailable(
            "Could not load pretrained ResNet50 weights. Check the network connection or configure a local Keras cache."
        ) from error

def extract_features(img_path):
    """Extract 2048-D feature vector from image using ResNet50."""
    try:
        img = load_img(img_path, target_size=(224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # The model outputs (1, 2048) with pooling='avg'.
        features = get_model().predict(img_array, verbose=0)
        return features.squeeze()  # Shape: (2048,)
    except ModelUnavailable:
        raise
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None
