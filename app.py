
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Paddy Leaf Disease Detection",
    page_icon="🌾",
    layout="centered"
)

# --------------------------------------------------
# CLASS NAMES
# Keep the same order used during model training
# --------------------------------------------------

class_names = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Rice Leaf"
]

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/best_paddy_model.keras"
    )


# --------------------------------------------------
# DISEASE MANAGEMENT INFORMATION
# --------------------------------------------------

disease_management = {

    "Bacterial Leaf Blight": {

        "type": "Bacterial disease",

        "cause": (
            "Caused by Xanthomonas oryzae pv. oryzae."
        ),

        "symptoms": [
            "Water-soaked spots or yellow streaks near leaf tips and edges.",
            "Yellowing that gradually spreads along the leaves.",
            "Leaves may turn straw-coloured and dry.",
            "Severely affected young plants may wilt."
        ],

        "precautions": [
            "Use disease-resistant or tolerant rice varieties.",
            "Use certified, disease-free seeds.",
            "Avoid excessive nitrogen fertilizer.",
            "Maintain proper field drainage and water management.",
            "Prevent irrigation water from infected fields flowing into healthy fields.",
            "Remove weed hosts and manage infected crop residues.",
            "Regularly inspect the field, especially during rainy and humid weather."
        ],

        "advice": (
            "Consult your local Krishi Vigyan Kendra (KVK) or Agriculture "
            "Department for confirmation and locally recommended management. "
            "Do not apply antibiotics or chemicals without expert guidance."
        )
    },

    "Brown Spot": {

        "type": "Fungal disease",

        "cause": (
            "Caused by the fungus Bipolaris oryzae, also known as "
            "Drechslera oryzae."
        ),

        "symptoms": [
            "Small, circular or oval brown spots may appear on leaves.",
            "Spots may have grey or light-coloured centres with darker margins.",
            "In severe infections, spots may join together and cause leaf drying.",
            "Infected grains may develop dark spots or become poorly filled."
        ],

        "precautions": [
            "Use certified, disease-free seeds.",
            "Choose resistant or tolerant rice varieties recommended for your region.",
            "Maintain balanced soil nutrition using recommended fertilizer doses.",
            "Correct nutrient deficiencies based on soil testing.",
            "Avoid water stress by maintaining appropriate irrigation.",
            "Manage infected crop residues after harvest.",
            "Remove weed hosts and regularly monitor the crop for new symptoms."
        ],

        "advice": (
            "Brown Spot can be associated with poor soil fertility and "
            "nutrient deficiencies. Consult your local KVK or Agriculture "
            "Department for soil testing and suitable management. "
            "Use fungicides only when recommended by an agricultural expert "
            "and according to the approved product label."
        )
    },

    "Healthy Rice Leaf": {

        "type": "No disease detected by the model",

        "cause": (
            "The model classified the uploaded image as a healthy rice leaf. "
            "This does not guarantee that the entire plant or field is disease-free."
        ),

        "symptoms": [
            "Leaves generally appear green and well-developed.",
            "No clear disease-like spots or streaks are identified by the model.",
            "Leaf structure appears relatively normal.",
            "Continue monitoring because early infections may not be visible."
        ],

        "precautions": [
            "Use certified, quality seeds and suitable rice varieties.",
            "Apply fertilizers according to soil testing and recommended doses.",
            "Maintain proper irrigation and field drainage.",
            "Avoid excessive nitrogen fertilizer.",
            "Keep the field and bunds free from weeds.",
            "Monitor plants regularly for spots, yellowing and wilting.",
            "Maintain field sanitation and manage crop residues properly.",
            "Seek agricultural advice if unusual symptoms appear."
        ],

        "advice": (
            "Continue good crop management and inspect your field regularly. "
            "A healthy prediction from this image classifier is not a "
            "guarantee that the crop is completely free from disease."
        )
    }
}


# --------------------------------------------------
# APPLICATION TITLE
# --------------------------------------------------

st.title("🌾 Paddy Leaf Disease Detection")

st.write(
    "Upload a rice leaf image to identify whether "
    "it is healthy or affected by a disease."
)

st.divider()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:
    model = load_model()

except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose a rice leaf image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Rice Leaf Image",
            width=350
        )

    except Exception:
        st.error("Unable to read this image. Please upload another image.")
        st.stop()


    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if st.button("Predict Disease", type="primary"):

        with st.spinner("Analyzing rice leaf image..."):

            # Resize image
            resized_image = image.resize((224, 224))

            # Convert image to array
            image_array = tf.keras.utils.img_to_array(
                resized_image
            )

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Model prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )

            # Get predicted class
            predicted_index = int(
                np.argmax(predictions[0])
            )

            predicted_class = class_names[predicted_index]

            # Get confidence
            confidence = float(
                predictions[0][predicted_index] * 100
            )


        # --------------------------------------------------
        # DISPLAY PREDICTION RESULT
        # --------------------------------------------------

        st.divider()

        st.subheader("🔍 Prediction Result")

        st.success(
            f"Predicted Class: {predicted_class}"
        )

        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )


        # --------------------------------------------------
        # CLASS-WISE PREDICTION SCORES
        # --------------------------------------------------

        st.subheader("Class-wise Prediction Scores")

        for index, class_name in enumerate(class_names):

            probability = float(
                predictions[0][index] * 100
            )

            st.write(
                f"**{class_name}: {probability:.2f}%**"
            )

            st.progress(
                probability / 100
            )


        # --------------------------------------------------
        # DISEASE MANAGEMENT AND PRECAUTIONS
        # --------------------------------------------------

        st.divider()

        st.subheader("🌱 Disease Management & Precautions")

        details = disease_management[predicted_class]


        # Disease information
        if predicted_class == "Healthy Rice Leaf":

            st.success(
                "The model predicts a healthy rice leaf."
            )

        else:

            st.warning(
                f"Possible {predicted_class} detected."
            )


        # Disease type
        st.write("### Disease Type")

        st.write(details["type"])


        # Cause
        st.write("### Cause / Classification")

        st.write(details["cause"])


        # Symptoms
        st.write("### Common Symptoms")

        for symptom in details["symptoms"]:

            st.markdown(f"- {symptom}")


        # Precautions
        st.write("### Recommended Precautions")

        for precaution in details["precautions"]:

            st.markdown(f"- {precaution}")


        # Agricultural expert advice
        st.info(
            f"**Agricultural Expert Advice:** {details['advice']}"
        )


        # --------------------------------------------------
        # DISCLAIMER
        # --------------------------------------------------

        st.caption(
            "Note: Predictions are based on image classification "
            "and are not a confirmed agricultural diagnosis."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Disclaimer: This is an educational AI image-classification "
    "prototype. Always confirm suspected diseases with a qualified "
    "agricultural expert before taking treatment decisions."
)
