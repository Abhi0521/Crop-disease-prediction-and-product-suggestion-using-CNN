import os
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tkinter import Tk, filedialog

# === 1. Set Paths ===
base_dir = os.getcwd()
json_path = os.path.join(base_dir, "disrecmnd.json")
model_path = os.path.join(base_dir, "crop_disease_model.h5")
label_path = os.path.join(base_dir, "class_labels.json")

# === 2. Load model, labels, and info ===
model = load_model(model_path)
with open(label_path, "r") as f:
    class_labels = json.load(f)
with open(json_path, "r") as f:
    disease_info = json.load(f)

# === 3. Image prediction function ===
def predict_disease(img_path):
    IMG_SIZE = (128, 128)
    img = load_img(img_path, target_size=IMG_SIZE)
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr)
    idx = np.argmax(preds)
    full_label = class_labels[idx]

    # Extract disease name only
    disease_name = full_label.split("___")[-1]
    if "_" in disease_name:
        disease_name = disease_name.split("_", 1)[-1].replace("_", " ")

    # Get recommendations
    info = disease_info.get(full_label, {})
    cure = info.get("cure", "No info available.")
    season = info.get("season", "No info available.")
    products = info.get("products", [])

    # Show output
    print(f"\n🦠 Disease Detected: {disease_name}")
    print(f"💊 Cure: {cure}")
    print(f"☀️ Recommended Season: {season}")
    print("🛒 Products:")
    for p in products:
        print(f"   - {p}")

    # Display image
    plt.imshow(img)
    plt.axis('off')
    plt.title(disease_name)
    plt.show()

# === 4. GUI File Picker for Uploading Image ===
if __name__ == "__main__":
    print("🔍 Please select an image to predict the crop disease...")
    root = Tk()
    root.withdraw()  # Hide the main Tkinter window
    file_path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )

    if file_path:
        predict_disease(file_path)
    else:
        print("⚠️ No file selected.")
