from flask import Flask, render_template, request, jsonify
import os
import uuid
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import requests
import random

# ----------------------------
# Flask Setup
# ----------------------------
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device("cpu")

# ----------------------------
# LOAD DENSENET MODEL
# ----------------------------
model = models.densenet121(pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 14)

model.load_state_dict(
    torch.load(os.path.join(BASE_DIR, "models", "densenet_model.pth"),
               map_location=device)
)

model = model.to(device)
model.eval()

print("✅ DenseNet model loaded successfully!")

# ----------------------------
# Preprocessing (IMPORTANT CHANGE)
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),   # MUST match training
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ----------------------------
# Labels
# ----------------------------
DISEASE_NAMES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia"
]

CAUSES_MAP = {
    "Atelectasis": ["Airway blockage", "Mucus plugging"],
    "Cardiomegaly": ["Heart enlargement", "Hypertension"],
    "Effusion": ["Fluid accumulation", "Infection"],
    "Infiltration": ["Infection", "Inflammation"],
    "Mass": ["Tumor", "Malignancy"],
    "Nodule": ["Benign growth", "Early tumor"],
    "Pneumonia": ["Bacterial infection", "Viral infection"],
    "Pneumothorax": ["Collapsed lung", "Trauma"],
    "Consolidation": ["Lung infection"],
    "Edema": ["Fluid overload"],
    "Emphysema": ["Smoking-related damage"],
    "Fibrosis": ["Lung scarring"],
    "Pleural Thickening": ["Chronic inflammation"],
    "Hernia": ["Diaphragm defect"]
}

# ----------------------------
# SIMPLE HEATMAP (fallback instead of Grad-CAM)
# ----------------------------
def generate_simple_heatmap(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))

    heatmap = cv2.applyColorMap(img, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    return overlay

# ----------------------------
# Routes
# ----------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    filename = f"{uuid.uuid4().hex}.png"
    image_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(image_path)

    img = Image.open(image_path).convert("RGB")

    with torch.no_grad():
        x = transform(img).unsqueeze(0).to(device)
        outputs = model(x)

        probs = torch.sigmoid(outputs)
        disease_probs = probs.squeeze(0).cpu().numpy()

    # ----------------------------
    # TOP-1 PREDICTION (CLEAN OUTPUT)
    # ----------------------------
    top_index = np.argmax(disease_probs)

    main_disease = DISEASE_NAMES[top_index]
    main_confidence = round(float(disease_probs[top_index]) * 100, 2)

    # ----------------------------
    # Additional Info
    # ----------------------------
    causes = CAUSES_MAP.get(main_disease, ["Multiple causes"])

    if main_confidence < 30:
        severity = "Low"
        recommendation = "Monitor condition"
    elif main_confidence < 60:
        severity = "Moderate"
        recommendation = "Consult doctor"
    else:
        severity = "High"
        recommendation = "Immediate medical attention"

    # ----------------------------
    # Heatmap
    # ----------------------------
    overlay = generate_simple_heatmap(image_path)

    heatmap_filename = f"heatmap_{filename}"
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, heatmap_filename), overlay)

    return render_template(
        "report.html",
        image_path="static/uploads/" + filename,
        overlay_path="static/uploads/" + heatmap_filename,
        disease=main_disease,
        probability=f"{main_confidence}%",
        severity=severity,
        recommendation=recommendation,
        causes=causes,
        report=f"Prediction: {main_disease} ({main_confidence}%)"
    )

# ----------------------------
# Prescription Route
# ----------------------------
@app.route('/prescription', methods=['POST'])
def prescription():
    data = request.get_json()

    disease = data.get("disease", "").split(",")[0].strip().lower()
    severity = data.get("severity", "Low")

    prescriptions = {
        "pneumonia": [{"medication": ["Azithromycin"], "care": ["Rest"], "treatment": ["Steam inhalation"]}],
        "effusion": [{"medication": ["Diuretics"], "care": ["Monitor"], "treatment": ["Thoracentesis"]}],
    }

    selected = random.choice(prescriptions.get(disease, [{
        "medication": ["Consult doctor"],
        "care": ["General monitoring"],
        "treatment": ["Further evaluation"]
    }]))

    return jsonify(selected)

# ----------------------------
# Chatbot
# ----------------------------
# ----------------------------
# Chatbot (FIXED)
# ----------------------------
def get_chatbot_response(prompt):
    try:
        response = requests.post(
            "http://127.0.0.1:11434/api/generate",
            json={
                "model": "phi3:mini",   # ✅ your working model
                "prompt": prompt,
                "stream": False
            },
            timeout=300
        )

        result = response.json()
        return result.get("response", "No response from model")

    except requests.exceptions.Timeout:
        return "⚠️ Model took too long to respond."

    except Exception as e:
        return f"⚠️ Error: {str(e)}"


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()

        if not data or "message" not in data:
            return jsonify({"response": "No input provided"})

        user_input = data["message"]

        # 🔥 Medical-aware prompt
        prompt = f"""
You are an AI medical assistant for a Chest X-ray Clinical Decision Support System.

User question: {user_input}

Give a short, clear, and safe explanation.
"""

        reply = get_chatbot_response(prompt)

        return jsonify({"response": reply})

    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"})
# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)