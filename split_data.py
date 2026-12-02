
import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

SOURCE_DIR = Path("data/Rice_leaves")
OUTPUT_DIR = Path("data/split")

classes = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Rice Leaf"
]

for class_name in classes:
    image_paths = list((SOURCE_DIR / class_name).glob("*"))

    image_paths = [
        path for path in image_paths
        if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    train_images, temp_images = train_test_split(
        image_paths,
        test_size=0.30,
        random_state=42
    )

    val_images, test_images = train_test_split(
        temp_images,
        test_size=0.50,
        random_state=42
    )

    for split_name, images in [
        ("train", train_images),
        ("validation", val_images),
        ("test", test_images)
    ]:
        destination = OUTPUT_DIR / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)

        for image_path in images:
            shutil.copy2(
                image_path,
                destination / image_path.name
            )

        print(f"{class_name} - {split_name}: {len(images)} images")

print("\nDataset splitting completed!")
