# 🚀 Quick Setup Guide

## Step-by-Step Installation

### 1️⃣ System Requirements
- **Python**: 3.13 or higher
- **RAM**: Minimum 8GB (16GB recommended)
- **Storage**: At least 5GB free space
- **OS**: Windows 10/11, macOS 10.15+, or Linux

### 2️⃣ Install Python 3.13
Download and install Python 3.13 from [python.org](https://www.python.org/downloads/)

**Verify installation:**
```bash
python --version
# Should output: Python 3.13.x
```

### 3️⃣ Clone the Repository
```bash
git clone https://github.com/Lucid-Lifo/Facial-Emotion-Detection-System.git
cd Facial-Emotion-Detection-System
```

### 4️⃣ Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 5️⃣ Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**This will install:**
- TensorFlow 2.20.0 + tf-keras
- PyTorch 2.9.0 + torchvision
- DeepFace, Transformers
- OpenCV, Librosa
- Streamlit and more

⏱️ **Installation time**: 5-10 minutes (depending on internet speed)

### 6️⃣ Verify Installation
```bash
python -c "import tensorflow as tf; import torch; import streamlit; print('✓ All packages installed!')"
```

### 7️⃣ Run the Application

**Start the Streamlit Web App:**
```bash
python -m streamlit run streamlit_app.py
```

**Or using streamlit directly:**
```bash
streamlit run streamlit_app.py
```

🌐 **Open your browser at:** http://localhost:8501

---

## 🔧 Troubleshooting

### Issue 1: Python Version Mismatch
**Error**: `This requires Python 3.13+`

**Solution**:
```bash
# Check your Python version
python --version

# Use specific Python version
python3.13 -m streamlit run streamlit_app.py
```

### Issue 2: TensorFlow/PyTorch Installation Fails
**Error**: `Could not find a version that satisfies the requirement...`

**Solution**:
```bash
# Install individually with specific versions
pip install tensorflow==2.20.0
pip install tf-keras==2.20.1
pip install torch==2.9.0 torchvision==0.24.0
```

### Issue 3: Streamlit Using Wrong Python
**Error**: `ModuleNotFoundError` in Streamlit

**Solution**:
```bash
# Use python -m to ensure correct environment
python -m streamlit run streamlit_app.py
```

### Issue 4: Webcam Not Working
**Error**: Camera not detected

**Solution**:
- Close other applications using the camera
- Check camera permissions in OS settings
- Try different browser if using web interface

### Issue 5: Audio Recording Fails
**Error**: `sounddevice` or `soundfile` errors

**Solution**:
```bash
pip install sounddevice soundfile scipy
```

---

## 📦 What Gets Downloaded

### First Time Running:
The following models will be automatically downloaded (requires internet):

1. **BERT Text Model**: ~500MB
   - `j-hartmann/emotion-english-distilroberta-base`

2. **DeepFace Models**: ~200MB
   - Facial detection and emotion recognition models

**Total**: ~700MB will be downloaded on first run

**Storage Location**:
- Windows: `C:\Users\<username>\.cache\huggingface\`
- macOS/Linux: `~/.cache/huggingface/`

---

## ✅ Verification Steps

After installation, verify everything works:

### 1. Test Text Emotion:
```python
from emotion_detection import classify_text_emotion
result = classify_text_emotion("I am so happy!")
print(result)  # Should print: joy
```

### 2. Test Imports:
```python
import tensorflow as tf
import torch
import cv2
import transformers
import streamlit
print("✓ All core libraries imported successfully")
```

### 3. Run Demo:
```bash
python demo_multimodal_emotion.py
```

---

## 🎯 Quick Start Commands

**Just want to run it?**
```bash
# Install everything
pip install -r requirements.txt

# Run the web app
streamlit run streamlit_app.py
```

**That's it!** Open http://localhost:8501 and start detecting emotions! 🎉

---

## 💡 Tips

1. **Use Virtual Environment**: Always recommended to avoid conflicts
2. **GPU Support**: For faster processing, install CUDA-enabled PyTorch
3. **Model Caching**: First run will be slow due to model downloads
4. **Internet Required**: Only for first-time model downloads

---

## 📞 Need Help?

- 📖 Read the [Full Documentation](README.md)
- 🐛 Report issues on [GitHub Issues](https://github.com/Lucid-Lifo/Facial-Emotion-Detection-System/issues)
- 💬 Check [Troubleshooting Section](#-troubleshooting)

---

<p align="center">Happy Emotion Detecting! 😊😢😠😮😱</p>
