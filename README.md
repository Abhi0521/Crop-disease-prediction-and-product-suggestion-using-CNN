# Crop Detection Project

## Overview

This repository contains a **Streamlit** web application that demonstrates **crop detection** using a deep learning model built with **TensorFlow**. The app allows users to upload aerial or satellite images of agricultural fields, run inference with a pretrained convolutional neural network, and visualize the model's predictions (e.g., crop type classification, health assessment).

## Features

- Interactive UI built with **Streamlit** for effortless image upload and result visualization.
- Real‑time inference using a TensorFlow model optimized for CPU inference on Windows.
- Visual overlays showing predicted crop categories and confidence heatmaps.
- Simple setup with a virtual environment to isolate dependencies.
- Extensible codebase – you can replace the model, add new visualizations, or integrate additional data sources.

## Architecture

```
+-----------------+     +-------------------+     +-------------------+
|  Streamlit UI  | --> |  Inference Engine | --> |  Visualization    |
+-----------------+     +-------------------+     +-------------------+
        ^                       ^                         ^
        |                       |                         |
   Image upload          TensorFlow model          Plot/heatmap
```

- **Streamlit UI** handles the web interface, file upload, and displaying results.
- **Inference Engine** loads the SavedModel (`model/`) and runs `model.predict` on the uploaded image.
- **Visualization** creates Matplotlib/Plotly figures to overlay predictions on the original image.

## Model Details

- Architecture: MobileNetV2 backbone fine‑tuned on a custom crop dataset.
- Input size: `224x224` RGB images.
- Output: Multi‑class softmax over 5 crop types (e.g., wheat, corn, rice, soy, barley).
- The model is stored in the `model/` directory (exported as a TensorFlow SavedModel).

## Data

The demonstration uses a small sample dataset of aerial images located in the `sample_data/` folder. For a real‑world deployment you would replace these with your own high‑resolution satellite images.

## Installation

1. **Clone the repository** (if not already done):
   ```
   git clone <repository-url>
   cd "e:/CROP DETECTION"
   ```
2. **Create a virtual environment** (recommended):
   ```
   python -m venv env
   .\env\Scripts\activate
   ```
3. **Install dependencies**:
   ```
   pip install -r requirements.txt
   # or install manually:
   pip install streamlit tensorflow pillow matplotlib numpy pandas
   ```

> **Tip:** If `requirements.txt` is missing, you can generate it with `pip freeze > requirements.txt` after installing the packages.

## Running the Application

Start the Streamlit server:
```bash
.\env\Scripts\streamlit.exe run new.py
```
The app will be accessible at `http://localhost:8501` in your web browser.

## Usage Guide

1. Open the URL displayed in the terminal (usually `http://localhost:8501`).
2. Click **"Browse files"** and select an image (PNG/JPEG) from `sample_data/` or your own collection.
3. Press **"Run Inference"** – the model will process the image and display:
   - The original image.
   - A heat‑map of predicted crop regions.
   - A table summarising confidence scores for each crop class.
4. Optionally adjust the **confidence threshold** slider to filter low‑confidence predictions.

## Screenshots

*(Replace the placeholders with actual screenshots of your app.)*

![App Home](./assets/app_home.png)

![Inference Result](./assets/inference_result.png)

## Project Structure

- `new.py` – Main Streamlit application file.
- `model/` – TensorFlow SavedModel directory.
- `sample_data/` – Example images for quick testing.
- `requirements.txt` – List of Python packages required.
- `README.md` – This documentation.
- `env/` – Virtual environment (generated after setup).

## Troubleshooting

- **Port already in use**: Run with a different port:
  ```bash
  .\env\Scripts\streamlit.exe run new.py --server.port 8502
  ```
- **Missing packages**: Re‑run the pip install command and ensure the virtual environment is activated.
- **GPU not detected**: This demo runs on CPU. To enable GPU, install `tensorflow-gpu` and ensure appropriate CUDA drivers are present.

## Contributing

Contributions are welcome! Feel free to:
- Submit bug reports or feature requests via GitHub Issues.
- Fork the repo, add improvements, and open a Pull Request.
- Add support for additional crop types or integrate GIS data sources.

## License

This project is provided **as‑is** for educational purposes. See the `LICENSE` file for more details.
