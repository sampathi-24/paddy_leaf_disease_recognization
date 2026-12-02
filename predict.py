
import numpy as np
import tensorflow as tf
from pathlib import Path

# Class names in the same order as training
class_names = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Rice Leaf"
]

# Load the best trained model
model = tf.keras.models.load_model(
    "models/best_paddy_model.keras"
)

# Get image path from user
image_path = input("Enter rice leaf image path: ")

# Check whether image exists
if not Path(image_path).is_file():
    print("Error: Image file not found.")

else:
    # Load and resize image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    # Convert image into array
    image_array = tf.keras.utils.img_to_array(image)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(image_array, verbose=0)

    # Get predicted class
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]

    # Get confidence
    confidence = predictions[0][predicted_index] * 100

    print("\nPrediction Result")
    print("-------------------------")
    print("Predicted Class:", predicted_class)
    print("Confidence:", round(float(confidence), 2), "%")
