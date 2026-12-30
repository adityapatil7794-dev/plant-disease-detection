# Plant Disease Detection 🌿

Automated plant disease detection using deep learning (PyTorch) with a Streamlit web app. Trained on the PlantVillage dataset achieving **99.45% test accuracy** with EfficientNet-B0.

## 📊 Results

| Model | Test Accuracy | Macro F1 | Params | CPU Latency |
|-------|--------------|----------|--------|-------------|
| **EfficientNet-B0** (transfer learning) | **99.45%** | **99.54%** | 4.07M | 18 ms |
| Baseline CNN (from scratch) | 96.55% | 96.78% | 1.18M | 35 ms |

**Best model:** EfficientNet-B0 fine-tuned on PlantVillage (15 classes, 3 crops)

## 🚀 Quick Start

### Local Development
```bash
# Clone the repo
git clone <your-repo-url>
cd plant-disease-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

### Streamlit Community Cloud Deployment
1. Push this repo to GitHub (public)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click "New app" → select your repo → branch `main` → file `app.py`
4. Click "Deploy!"

## 📁 Project Structure

```
plant-disease-detection/
├── app.py                      # Streamlit web app
├── requirements.txt            # Pinned dependencies (CPU-only PyTorch)
├── .gitignore                  # Excludes dataset, venv, checkpoints
├── README.md                   # This file
├── data/
│   ├── recommendations.json    # Disease info & treatment guidance
│   ├── splits.csv              # 70/15/15 train/val/test split (leakage-free)
│   └── dataset_audit.json      # Dataset statistics
├── models/
│   ├── best_model.pt           # Published best model (EfficientNet-B0)
│   └── model_info.json         # Model metadata + test metrics
├── outputs/
│   ├── checkpoints/            # Training checkpoints
│   ├── metrics/                # Evaluation metrics (CSV, JSON)
│   └── figures/                # Plots (confusion matrix, Grad-CAM, curves)
├── samples/                    # Sample images for demo
├── report/                     # Word report (problem, method, results)
└── src/
    ├── config.py               # Central configuration
    ├── preprocess.py           # Dataset scanning, splitting, transforms
    ├── models.py               # Model definitions (CNN, EfficientNet, ResNet)
    ├── train.py                # Training script
    ├── evaluate.py             # Evaluation & metrics generation
    ├── gradcam.py              # Grad-CAM implementation
    └── predict.py              # Inference helpers
```

## 🧪 Training & Evaluation

### Reproduce Results
```bash
# Activate venv
source venv/bin/activate

# 1. Build leakage-free splits (run once)
python src/preprocess.py

# 2. Train models
python src/train.py --arch baseline_cnn
python src/train.py --arch efficientnet_b0

# 3. Evaluate on test set (generates all metrics & figures)
python src/evaluate.py

# 4. Publish best model to models/best_model.pt
python src/train.py --finalize
```

### Key Features
- **Leakage-free splits:** 70/15/15 with dHash near-duplicate detection
- **Augmentation:** Train-only (RandomResizedCrop, flips, rotation, ColorJitter)
- **Class balancing:** WeightedRandomSampler for imbalanced classes
- **Transfer learning:** EfficientNet-B0 (ImageNet pretrained) with head → fine-tune phases
- **Evaluation:** Accuracy, precision, recall, F1 (macro/weighted), confusion matrix, per-class metrics, Grad-CAM, latency

## 🌐 Streamlit App Features

- **Input methods:** File upload, camera capture, sample images
- **Outputs:** Disease name, healthy/diseased status, confidence, top-3 predictions
- **Explainability:** Grad-CAM heatmap overlay showing model attention
- **Recommendations:** Symptom descriptions, actions, prevention from `data/recommendations.json`
- **Low-confidence warning:** Alerts when confidence < 50%
- **Mobile-friendly:** Responsive green theme, works in light/dark mode
- **Cached model:** `@st.cache_resource` for fast subsequent predictions

## 📋 Supported Crops & Diseases

| Crop | Classes |
|------|---------|
| **Tomato** | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Mosaic virus, Yellow leaf curl virus, Healthy |
| **Potato** | Early blight, Late blight, Healthy |
| **Pepper (bell)** | Bacterial spot, Healthy |

## ⚠️ Limitations

- **Training data:** PlantVillage lab images (controlled lighting, clean backgrounds)
- **Field deployment:** Performance may degrade on field photos with complex backgrounds
- **Non-leaf images:** Stems, fruit, whole plants, or non-plant photos may still get confident predictions
- **Not a diagnosis:** Always confirm with local agriculture experts before treatment
- **Fungicides don't work** on viral/bacterial diseases

## 🔮 Future Work

- [ ] Field-data fine-tuning for real-world robustness
- [ ] Add more crops (corn, wheat, rice, apple, grape, etc.)
- [ ] Object detection for multi-leaf / whole-plant images
- [ ] Mobile app (TensorFlow Lite / Core ML export)
- [ ] Severity estimation (not just classification)
- [ ] Multilingual recommendations

## 📄 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- [PlantVillage Dataset](https://plantvillage.psu.edu/) by Hughes & Salathé
- PyTorch, torchvision, Streamlit communities
- EfficientNet by Tan & Le (ICML 2019)
- Grad-CAM by Selvaraju et al. (ICCV 2017)

---

**Live Demo:** [https://plant-disease-detection.streamlit.app](https://plant-disease-detection.streamlit.app) *(add your deployed URL after deployment)*