# SkinSight 🔬
### AI-Powered Skin Cancer Detection Web App

SkinSight is a portfolio project that uses a **real pretrained VGG16 model** (trained on the ISIC skin lesion dataset) to classify skin lesions as cancerous or non-cancerous. Powered by the Hugging Face Inference API — no local GPU or training needed.

---

## ✅ Current Status
| Feature | Status |
|---|---|
| Pretrained AI model | ✅ VRJBro/skin-cancer-detection (VGG16, 97.5% accuracy) |
| Real predictions | ✅ Via Hugging Face Inference API |
| Glassmorphism dark blue UI | ✅ |
| Confidence scores | ✅ |
| Risk meter | ✅ |
| ABCDE guide | ✅ |
| Scan history (deletable) | ✅ |
| Flask backend | ✅ |
| Custom model training | ⬜ Optional (see train.py) |

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/skinsight.git
cd skinsight
```

### 2. Create and activate conda environment
```bash
conda create -n skinsight-env python=3.10
conda activate skinsight-env
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:5000
```

### 6. Get a free Hugging Face token
- Go to https://huggingface.co/settings/tokens
- Click "New token" → copy it
- Paste it into the app and click Save

That's it — real AI predictions! 🎉

---

## 📁 Project Structure
```
skinsight/
├── app.py                    ← Flask server
├── train.py                  ← Optional: train your own model
├── requirements.txt          ← App dependencies (flask + requests only)
├── requirements_training.txt ← Training dependencies (torch etc.)
├── README.md
├── .gitignore
├── templates/
│   └── index.html            ← Full glassmorphism frontend
├── models/                   ← Put custom .pth model here (optional)
├── data/                     ← Put dataset here for training (optional)
│   ├── train/benign/
│   ├── train/malignant/
│   ├── test/benign/
│   └── test/malignant/
└── notebooks/                ← Colab notebooks (optional)
```

---

## 🤖 Model Info
- **Model:** VRJBro/skin-cancer-detection
- **Architecture:** VGG16 (CNN)
- **Dataset:** ISIC skin lesion dataset
- **Output:** Cancerous / Non-cancerous
- **Accuracy:** 97.5% on test set
- **Hosted on:** Hugging Face (free inference API)

---

## ⚠️ Disclaimer
SkinSight is an **educational portfolio project only**. It is NOT a medical device. Always consult a qualified dermatologist for skin health concerns.

---

*Built by [Your Name] · Portfolio Project · 2025*
