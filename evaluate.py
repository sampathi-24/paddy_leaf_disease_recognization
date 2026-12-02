
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_loader import test_dataset, train_dataset

# Load the best saved model
model = tf.keras.models.load_model(
    "models/best_paddy_model.keras"
)

# Evaluate model on test dataset
test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTest Results")
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))

# Get actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_dataset
])

# Predict test images
predictions = model.predict(test_dataset)

# Convert probabilities into class predictions
y_pred = np.argmax(predictions, axis=1)

# Get class names
class_names = train_dataset.class_names

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names
    )
)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", xticks_rotation=45)
plt.title("Paddy Leaf Disease - Confusion Matrix")
plt.tight_layout()

# Save confusion matrix
plt.savefig("screenshots/confusion_matrix.png")
plt.show()

print("\nEvaluation completed successfully!")
