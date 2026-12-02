
import tensorflow as tf
from pathlib import Path

from model import create_model
from data_loader import train_dataset, validation_dataset

# Training settings
EPOCHS = 10

# Create models directory
Path("models").mkdir(exist_ok=True)

# Create the model
model = create_model()

# Display model information
model.summary()

# Define callbacks
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="models/best_paddy_model.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Train the model
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        model_checkpoint
    ]
)

# Save the final model
model.save("models/paddy_leaf_disease_model.keras")

print("\nTraining completed successfully!")
print("Best model: models/best_paddy_model.keras")
print("Final model: models/paddy_leaf_disease_model.keras")
