# 🌾 Paddy Leaf Disease Detection Using Deep Learning

An AI-powered image classification application that identifies rice leaf conditions using **MobileNetV2 and Transfer Learning**. The application classifies uploaded images into three categories and provides disease management information and preventive recommendations.

## 📌 Project Overview

Rice crops are affected by various diseases that can reduce agricultural productivity. This project uses deep learning and computer vision to identify two common rice leaf diseases and distinguish them from healthy leaves.

The trained model is integrated with a Streamlit web application that allows users to upload rice leaf images and receive predictions with confidence scores and relevant agricultural precautions.

## ✨ Features

- Rice leaf image classification.
- Three-class disease detection.
- Transfer learning using MobileNetV2.
- Image preprocessing and resizing.
- Prediction confidence scores.
- Class-wise prediction probabilities.
- Disease symptoms and management recommendations.
- Preventive guidance for healthy rice leaves.
- Interactive Streamlit web interface.
- Model evaluation using precision, recall, F1-score and confusion matrix.

## 🦠 Disease Categories

The model identifies three classes:

1. **Bacterial Leaf Blight** – A bacterial disease caused by *Xanthomonas oryzae* pv. *oryzae*.
2. **Brown Spot** – A fungal disease caused by *Bipolaris oryzae*.
3. **Healthy Rice Leaf** – Rice leaves classified as healthy by the model.

## 🛠️ Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- Deep Learning and CNN
- Transfer Learning
- NumPy and Pandas
- Scikit-learn
- Matplotlib and Seaborn
- Pillow
- Streamlit

## 📂 Project Structure

```text
paddy_leaf_disease_recognization/
│
├── data/
│   ├── Rice_leaves/
│   └── split/
│       ├── train/
│       ├── validation/
│       └── test/
│
├── models/
│   └── best_paddy_model.keras
│
├── notebooks/
│
├── screenshots/
│   └── confusion_matrix.png
│
├── app.py
├── data_loader.py
├── evaluate.py
├── model.py
├── predict.py
├── split_data.py
├── train.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 📊 Dataset Information

Dataset: [Rice Disease Dataset – Kaggle](https://www.kaggle.com/datasets/anshuhlm257/rice-disease-dataset)

Three categories were selected from the dataset.

| Class | Images |
|---|---:|
| Bacterial Leaf Blight | 636 |
| Brown Spot | 646 |
| Healthy Rice Leaf | 653 |
| **Total** | **1,935** |

### Dataset Splitting

The dataset was divided into training, validation and testing sets.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 1,354 | 70% |
| Validation | 290 | 15% |
| Testing | 291 | 15% |
| **Total** | **1,935** | **100%** |

Images were resized to 224 × 224 pixels and processed as RGB images.

## 🧠 Model Architecture

This project uses **MobileNetV2**, a pretrained convolutional neural network, through transfer learning.

### Model workflow

1. Input rice leaf images.
2. Resize images to 224 × 224.
3. Apply MobileNetV2 preprocessing.
4. Extract image features using pretrained MobileNetV2.
5. Apply Global Average Pooling.
6. Apply Dropout for regularization.
7. Use a Dense layer with three output classes and Softmax activation.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | MobileNetV2 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 × 3 |
| Batch size | 16 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Output activation | Softmax |

The pretrained MobileNetV2 layers were frozen during initial training, and the final classification layer was trained for the three rice leaf categories.

## 📈 Model Performance

The model was evaluated using 291 previously unseen test images.

**Test Accuracy: 97.25%**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Bacterial Leaf Blight | 0.96 | 0.98 | 0.97 |
| Brown Spot | 0.97 | 0.95 | 0.96 |
| Healthy Rice Leaf | 0.99 | 0.99 | 0.99 |
| **Overall Accuracy** | | | **97.25%** |

## Application Demo

### Application Screenshot
![Paddy Disease Detection App](screenshots/app_home.png)

### Video Demonstration
[Watch the 30-second application demo](screenshots/app_demo.mp4)

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

### Training Results

- Training accuracy after 10 epochs: 97.05%
- Validation accuracy: 95.86%
- Test accuracy: 97.25%
- Test loss: 0.0973

## 🖥️ Streamlit Application

The application provides an interactive interface where users can:

1. Upload a rice leaf image.
2. View the uploaded image.
3. Click the Predict Disease button.
4. View the predicted disease category.
5. Check the confidence score and class-wise probabilities.
6. Read disease symptoms and recommended precautions.
7. View preventive agricultural guidance for healthy leaves.

The application provides educational guidance and does not replace professional agricultural diagnosis.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sampathi-24/paddy_leaf_disease_recognization.git
```

### 2. Navigate to the project folder

```bash
cd paddy_leaf_disease_recognization
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the dataset

Download the Rice Disease Dataset from Kaggle and place the three selected class folders inside:

```text
data/Rice_leaves/
```

The folders must be named:

- Bacterial Leaf Blight
- Brown Spot
- Healthy Rice Leaf

### 7. Prepare the dataset

```bash
python split_data.py
```

### 8. Train the model

```bash
python train.py
```

The best trained model will be saved at:

```text
models/best_paddy_model.keras
```

### 9. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 🔮 Future Improvements

- Add more rice leaf disease categories.
- Improve model generalization using diverse field images.
- Compare MobileNetV2 with EfficientNet and ResNet architectures.
- Add more detailed disease management recommendations.
- Deploy the application online.
- Improve prediction reliability using additional datasets and external validation.

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes. Model predictions are not confirmed agricultural diagnoses. Consult qualified agricultural experts before making crop treatment decisions.

## 👨‍💻 Author

**Sampathi Varaprasad**

- GitHub: [sampathi-24](https://github.com/sampathi-24)
- LinkedIn: [Sampathi Prasad](https://linkedin.com/in/sampathi-prasad-85b5a92b)

---

⭐ If you find this project useful, consider giving the repository a star!