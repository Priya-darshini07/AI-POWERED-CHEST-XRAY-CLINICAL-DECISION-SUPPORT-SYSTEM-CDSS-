from flask import Flask, render_template, request, jsonify
import os
import uuid
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import requests
import json

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device("cpu")

# ---------------- MODEL ----------------
class MultiDiseaseCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 14)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

multidisease_model = MultiDiseaseCNN().to(device)
multidisease_model.load_state_dict(
    torch.load(os.path.join(BASE_DIR, "models", "multidisease_model.pth"),
               map_location=device)
)
multidisease_model.eval()
print("Model loaded successfully!")

# ---------------- PREPROCESS ----------------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

DISEASE_NAMES = [
    "Atelectasis","Cardiomegaly","Effusion","Infiltration",
    "Mass","Nodule","Pneumonia","Pneumothorax",
    "Consolidation","Edema","Emphysema","Fibrosis",
    "Pleural Thickening","Hernia"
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

# ---------------- GRADCAM ----------------
def generate_gradcam(model, image_tensor, target_layer):
    gradients, activations = [], []

    def fw_hook(m, i, o): activations.append(o)
    def bw_hook(m, gi, go): gradients.append(go[0])

    h1 = target_layer.register_forward_hook(fw_hook)
    h2 = target_layer.register_full_backward_hook(bw_hook)

    output = model(image_tensor)
    model.zero_grad()
    output.sum().backward()

    weights = torch.mean(gradients[0], dim=[2,3], keepdim=True)
    cam = torch.sum(weights * activations[0], dim=1).squeeze()

    cam = torch.relu(cam).detach().cpu().numpy()
    cam = cv2.resize(cam, (64,64))
    cam = (cam - cam.min()) / (cam.max() + 1e-8)

    h1.remove()
    h2.remove()
    return cam

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    filename = f"{uuid.uuid4().hex}.png"
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    img = Image.open(path).convert("RGB")

    with torch.no_grad():
        x = transform(img).unsqueeze(0)
        outputs = multidisease_model(x)
        probs = torch.sigmoid(outputs).squeeze().numpy()

    top_idx = int(np.argmax(probs))
    disease = DISEASE_NAMES[top_idx]
    conf = round(float(probs[top_idx]) * 100, 2)

    causes = CAUSES_MAP.get(disease, ["Multiple causes"])

    if conf < 30:
        severity = "Low"
        recommendation = "Monitor condition"
    elif conf < 60:
        severity = "Moderate"
        recommendation = "Consult doctor"
    else:
        severity = "High"
        recommendation = "Immediate medical attention"

    cam = generate_gradcam(multidisease_model, x, multidisease_model.conv2)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    original = cv2.resize(cv2.imread(path), (64,64))
    overlay = np.uint8(0.6*original + 0.4*heatmap)

    heat_name = "heat_"+filename
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, heat_name), overlay)

    return render_template("report.html",
        image_path="static/uploads/"+filename,
        overlay_path="static/uploads/"+heat_name,
        disease=disease,
        probability=f"{conf}%",
        severity=severity,
        recommendation=recommendation,
        causes=causes,
        report=f"{disease} ({conf}%)"
    )

# ---------------- PRESCRIPTION ----------------
MEDICATIONS_MAP = {
    "Atelectasis": ["Chest physiotherapy", "Bronchodilators"],
    "Cardiomegaly": ["ACE inhibitors", "Beta blockers"],
    "Effusion": ["Diuretics", "Drainage if severe"],
    "Infiltration": ["Antibiotics", "Anti-inflammatory drugs"],
    "Mass": ["Oncology referral", "Biopsy required"],
    "Nodule": ["CT scan follow-up", "Observation"],
    "Pneumonia": ["Azithromycin/Amoxicillin", "Paracetamol"],
    "Pneumothorax": ["Oxygen therapy", "Needle decompression if severe"],
    "Consolidation": ["Antibiotics", "Supportive care"],
    "Edema": ["Diuretics (Furosemide)"],
    "Emphysema": ["Bronchodilators", "Steroid inhalers"],
    "Fibrosis": ["Pirfenidone", "Nintedanib"],
    "Pleural Thickening": ["Anti-inflammatory drugs"],
    "Hernia": ["Surgical consultation"],
}

CARE_MAP = {
    "Atelectasis": ["Deep breathing exercises", "Incentive spirometry", "Early mobilisation"],
    "Cardiomegaly": ["Low‑sodium diet", "Monitor blood pressure daily", "Fluid restriction"],
    "Effusion": ["Semi‑recumbent position", "Monitor oxygen saturation", "Respiratory physiotherapy"],
    "Infiltration": ["Complete antibiotic course", "Chest physiotherapy", "Nutrition support"],
    "Mass": ["Pain management", "Nutritional counselling", "Smoking cessation"],
    "Nodule": ["Regular CT surveillance", "Avoid smoking", "Infection prevention"],
    "Pneumonia": ["Bed rest", "Steam inhalation", "Plenty of fluids"],
    "Pneumothorax": ["Avoid air travel", "No strenuous activity", "Oxygen if needed"],
    "Consolidation": ["Hydration", "Chest percussion", "Monitor fever"],
    "Edema": ["Elevate legs", "Low‑salt diet", "Daily weight monitoring"],
    "Emphysema": ["Pulmonary rehabilitation", "Oxygen therapy at home", "Avoid respiratory irritants"],
    "Fibrosis": ["Oxygen therapy", "Pulmonary rehab", "Vaccination (flu, pneumonia)"],
    "Pleural Thickening": ["Breathing exercises", "Monitor dyspnoea", "Smoking cessation"],
    "Hernia": ["Avoid heavy lifting", "High‑fibre diet to prevent constipation", "Abdominal binder"],
}

TREATMENT_MAP = {
    "Atelectasis": ["Bronchoscopy if unresolved", "Positive pressure ventilation"],
    "Cardiomegaly": ["Echocardiogram follow‑up", "Lifestyle modification programme"],
    "Effusion": ["Therapeutic thoracentesis", "Pleurodesis for recurrent cases"],
    "Infiltration": ["Adjust antibiotics based on culture", "Corticosteroids if needed"],
    "Mass": ["Surgical resection", "Radiotherapy / Chemotherapy"],
    "Nodule": ["PET‑CT evaluation", "Needle biopsy if grows"],
    "Pneumonia": ["Switch to IV antibiotics if severe", "Oxygen support"],
    "Pneumothorax": ["Chest tube insertion", "Chemical pleurodesis"],
    "Consolidation": ["Antibiotic tailoring", "Chest physiotherapy"],
    "Edema": ["Adjust diuretic dose", "Treat underlying cause (heart/kidney)"],
    "Emphysema": ["Lung volume reduction surgery", "Bullectomy"],
    "Fibrosis": ["Antifibrotic therapy", "Lung transplant evaluation"],
    "Pleural Thickening": ["Decortication surgery", "Pain management"],
    "Hernia": ["Laparoscopic repair", "Open herniorrhaphy"],
}

@app.route('/prescription', methods=['POST'])
def prescription():
    data = request.get_json()
    disease = data.get("disease", "")
    severity = data.get("severity", "Low")

    medications = MEDICATIONS_MAP.get(disease, ["Consult doctor"])
    care = CARE_MAP.get(disease, ["General supportive care", "Monitor symptoms"])
    treatment = TREATMENT_MAP.get(disease, ["Further evaluation needed"])

    if severity == "High":
        tests = ["CT scan", "Blood test", "Immediate consultation"]
    elif severity == "Moderate":
        tests = ["Follow-up X-ray", "Doctor visit"]
    else:
        tests = ["Routine monitoring"]

    return jsonify({
        "medications": medications,
        "care": care,
        "treatment": treatment,
        "tests": tests
    })

# ---------------- CHAT (Ollama phi3:mini) ----------------
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_msg = data.get("message", "")
    disease = data.get("disease", "unknown condition")

    if not user_msg:
        return jsonify({"response": "Please ask a medical question."})

    # Build prompt with disease context
    prompt = f"""You are a helpful, concise medical AI assistant. The patient has been diagnosed with {disease} based on a chest X-ray.
Answer the following question accurately and helpfully. If you don't know, say so.

Question: {user_msg}

Answer:"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi3:mini",
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.7, "max_tokens": 300}
            },
            timeout=300
        )

        if response.status_code == 200:
            result = response.json()
            bot_reply = result.get("response", "I'm sorry, I couldn't generate a response.")
        else:
            bot_reply = f"Ollama error (status {response.status_code}). Make sure Ollama is running with 'ollama serve'."

    except requests.exceptions.ConnectionError:
        bot_reply = "⚠️ Cannot connect to Ollama. Please start Ollama (`ollama serve`) and ensure the model `phi3:mini` is pulled."
    except Exception as e:
        bot_reply = f"⚠️ Error: {str(e)}"

    return jsonify({"response": bot_reply})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)