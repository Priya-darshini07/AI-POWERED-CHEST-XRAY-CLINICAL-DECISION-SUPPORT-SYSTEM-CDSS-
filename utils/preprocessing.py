import cv2
import numpy as np

def preprocess_image(image_path):
    """
    Reads image, converts to grayscale, resizes to 224x224,
    expands dimensions for model.
    """

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Could not read the uploaded image.")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)

    return img
