
import tensorflow as tf

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Dataset paths
train_dir = "data/split/train"
validation_dir = "data/split/validation"
test_dir = "data/split/test"

# Load training images
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

# Load validation images
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    validation_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Load testing images
test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Display class names
print("\nClasses:", train_dataset.class_names)

# Verify image batches
for images, labels in train_dataset.take(1):
    print("\nImage batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Pixel value range:", images.numpy().min(), "to", images.numpy().max())

print("\nAll datasets loaded successfully!")
