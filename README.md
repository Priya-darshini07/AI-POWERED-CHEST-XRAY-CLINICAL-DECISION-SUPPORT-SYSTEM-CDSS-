#  AI-Powered Chest X-ray Clinical Decision Support System (CDSS)

This project is an AI-driven Clinical Decision Support System designed to assist in the analysis of chest X-ray images. It leverages deep learning and explainable AI techniques to detect multiple thoracic diseases and provide meaningful clinical insights.

---

##  Features

-  Multi-disease detection (14 thoracic conditions) using DenseNet
-  Explainable AI with heatmap visualization (region highlighting)
-  AI chatbot for medical query assistance (powered by local LLM via Ollama)
-  Automated prescription recommendations based on disease severity
-  User-friendly web interface for real-time analysis

---

##  Model Details

- Architecture: DenseNet121
- Task: Multi-label classification
- Input: Chest X-ray images
- Output: Disease prediction with confidence score

---

##  Tech Stack

- Python
- PyTorch
- Flask
- OpenCV
- HTML, CSS, JavaScript
- Ollama (Local LLM - phi2/mistral)

---

##  System Workflow

1. Upload chest X-ray image  
2. Model predicts disease(s)  
3. Heatmap highlights affected regions  
4. System generates report  
5. Chatbot answers medical queries  
6. Prescription module suggests treatment  

---

##  How to Run

```bash
# Start LLM server
ollama serve

# Run Flask app
python app.py
