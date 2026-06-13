import streamlit as st
import json
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# === Custom CSS Styling ===
st.markdown("""
    <style>
        .stApp {
            background-image: linear-gradient(45deg, #006400, #a0d911);
            color: white;
            min-height: 100vh;
            padding-bottom: 100px;
            background-size: cover;
            background-attachment: fixed;
        }

        section[data-testid="stSidebar"] {
            background-color: orange !important;
            color: white !important;
        }

        .sidebar .sidebar-content h1 {
            color: red !important;
        }

        .title {
            font-size: 36px;
            color: white;
            text-align: center;
            text-shadow: 0px 4px 6px rgba(0, 0, 0, 0.4);
            transition: transform 0.3s ease;
        }

        .title:hover {
            transform: scale(1.1);
        }

        .footer {
            position: fixed;
            bottom: 0;
            left: 0;
            width: 100%;
            background-color: #006400;
            color: white;
            text-align: center;
            padding: 15px 10px;
            font-size: 16px;
            border-top: 5px solid orange;
            box-shadow: 0 -8px 15px rgba(0, 0, 0, 0.2);
            z-index: 999;
            animation: footerAnimation 5s ease-in-out infinite alternate;
        }

        @keyframes footerAnimation {
            0% {
                transform: translateY(5px);
                opacity: 0.6;
            }
            100% {
                transform: translateY(-5px);
                opacity: 1;
            }
        }

        .output-text {
            color: white;
            font-size: 18px;
            font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

# === Load Model and Data ===
model = load_model("crop_disease_model.h5")
with open("class_labels.json", "r") as f:
    class_labels = json.load(f)
with open("disrecmnd.json", "r") as f:
    disease_info = json.load(f)

IMG_SIZE = (128, 128)

# === Navigation Sidebar ===
st.sidebar.title("🌾 AgriCare AI")
nav = st.sidebar.radio("Navigate", ["Home", "Upload & Predict", "Model", "Contact"])

# === Pages ===
if nav == "Home":
    st.markdown('<h1 class="title">🌿 Welcome to AgriCare AI</h1>', unsafe_allow_html=True)
    st.markdown("""
        #### AI-Powered Crop Health Detection  
        - Upload leaf images  
        - Detect diseases instantly  
        - Get solutions for better yield 🌱  
    """)

elif nav == "Upload & Predict":
    st.title("📷 Upload & Predict Crop Disease")
    uploaded_file = st.file_uploader("Choose a crop image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width=300)

        img = image.resize(IMG_SIZE)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)
        pred_index = np.argmax(prediction)
        raw_label = class_labels[pred_index]

        # Clean the disease name
        if "___" in raw_label:
            disease_name = raw_label.split("___")[1].replace("_", " ").title()
        else:
            disease_name = raw_label.replace("_", " ").title()

        # Get info from JSON
        details = disease_info.get(raw_label, {})
        cure = details.get("cure", "No cure information available.")
        season = details.get("season", "No season recommendation available.")
        products = details.get("products", [])

        # Display results
        st.markdown(f'<p class="output-text">🦠 Disease Detected: {disease_name}</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="output-text">💊 Cure: {cure}</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="output-text">☀️ Recommended Season: {season}</p>', unsafe_allow_html=True)

        if products:
            st.markdown('<p class="output-text">🛒 Products:</p>', unsafe_allow_html=True)
            for product in products:
                st.markdown(f'<p class="output-text">- {product}</p>', unsafe_allow_html=True)

elif nav == "Model":
    st.title("🧠 Model Info")
    st.markdown(f"""
    - **Model Type**: CNN  
    - **Framework**: TensorFlow / Keras  
    - **Image Size**: 128 x 128 px  
    - **Output Classes**: {len(class_labels)}  
    - **Optimizer**: Adam  
    """)

elif nav == "Contact":
    st.title("📞 Contact Us")
    st.markdown("""
    **AgriCare AI Team**  
    📧 Email: support@agricareai.org  
    🌐 Website: www.agricareai.org  
    📍 Location: Trivandrum, Kerala  
    """)

# === Footer ===
st.markdown('<div class="footer">Made with ❤️ by AgriCare Team | © 2025</div>', unsafe_allow_html=True)
















