"""
streamlit_app.py
Streamlit front-end for MNIST digit classification using a PyTorch model.
Save the trained model as 'mnist_cnn.pt' in the same folder.
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image, ImageOps

st.set_page_config(page_title="🧠 MNIST Digit Classifier (PyTorch)", layout="centered")

st.title("🧠 MNIST Digit Classifier (PyTorch)")
st.write("Upload an image (PNG/JPG). App expects a single handwritten digit on a light background.")

# --- Model definition (same as used in training script) ---
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * 13 * 13, 10)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

# --- Model loading ---
@st.cache_resource
def load_model():
    model = SmallCNN()
    model.load_state_dict(torch.load("mnist_cnn.pt", map_location="cpu"))
    model.eval()
    return model

model = None
try:
    model = load_model()
except Exception as e:
    st.warning("⚠️ Model not found. Please place `mnist_cnn.pt` in the same folder.")
    st.text(str(e))

# --- Image upload and prediction ---
uploaded_file = st.file_uploader("Upload a digit image (28×28 recommended)", type=["png", "jpg", "jpeg"])
if uploaded_file and model:
    img = Image.open(uploaded_file).convert("L")
    st.image(img, caption="Uploaded image (grayscale)", width=200)

    # Resize and normalize
    img_resized = ImageOps.fit(img, (28, 28), Image.LANCZOS)
    arr = np.array(img_resized).astype("float32") / 255.0

    # Invert colors if necessary (white digit on black background)
    if arr.mean() > 0.5:
        arr = 1.0 - arr

    tensor = torch.tensor(arr).unsqueeze(0).unsqueeze(0)  # shape: (1, 1, 28, 28)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        label = torch.argmax(probs, dim=1).item()
        confidence = probs.max().item()

    st.subheader(f"Predicted digit: **{label}**")
    st.caption(f"Confidence: {confidence:.3f}")

