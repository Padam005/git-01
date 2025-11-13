# Streamlit Web UI - Quick Start Guide

## 🚀 Launch the App

```bash
streamlit run streamlit_app.py
```

The app will automatically open in your default browser at `http://localhost:8501`

## 📱 Features

### Three Input Sections

1. **📝 Text Emotion**
   - Type or paste any text
   - Click "Analyze Text"
   - See emotion prediction with confidence score

2. **🎤 Voice Emotion**
   - Upload a .wav audio file
   - Or use the recording option (terminal-based)
   - Click "Analyze Voice"
   - View detected emotion

3. **😊 Facial Emotion**
   - **Option A**: Upload an image (JPG, PNG)
   - **Option B**: Use webcam to capture photo
   - Click "Analyze Face"
   - See facial emotion detected

### Multimodal Fusion

After analyzing 2 or more modalities:
- Click "🎯 Combine Results"
- See individual predictions summarized
- View final combined emotion with confidence
- Get interpretation (Strong/Moderate/Mixed signals)

## ⚙️ Settings (Sidebar)

### Fusion Strategy
Choose how to combine results:

- **Weighted Voting** (Default)
  - Best for most scenarios
  - Weighs predictions by confidence
  
- **Majority Voting**
  - Simple vote count
  - Each modality gets equal weight
  
- **Average Confidence**
  - Averages confidence scores
  - Good for consistent signals

## 🎨 UI Features

- **Color-coded emotions**: Each emotion has its own color theme
- **Confidence bars**: Visual representation of prediction confidence
- **Real-time analysis**: Instant results as you interact
- **Responsive design**: Works on desktop and tablet
- **Emoji indicators**: Visual emotion representation

## 📊 Sample Workflow

### Example 1: Text + Voice
1. Enter text: "I'm so excited about this!"
2. Upload happy_voice.wav
3. Analyze both
4. Click "Combine Results"
5. See final emotion: JOY with 92% confidence

### Example 2: All Three Modalities
1. Text: "I'm fine" (neutral)
2. Voice: sad_voice.wav (sadness detected)
3. Photo: Upload sad face image
4. Combine: System detects SADNESS (catches inconsistency!)

### Example 3: Webcam Capture
1. Click camera icon in Face section
2. Allow camera access
3. Position face in frame
4. Take picture
5. Analyze facial expression
6. Get instant emotion result

## 🎯 Emotion Labels

The app detects these emotions:

| Emotion | Emoji | Color |
|---------|-------|-------|
| Happy/Joy | 😊😄 | Yellow |
| Sad/Sadness | 😢 | Light Blue |
| Angry/Anger | 😠 | Orange |
| Neutral | 😐 | Gray |
| Fear | 😨 | Purple |
| Surprise | 😲 | Light Orange |
| Disgust | 🤢 | Green |

## 💡 Tips

### For Best Results

**Text:**
- Use complete sentences
- Natural language (not keywords)
- Express emotion clearly

**Voice:**
- Clear audio, minimal background noise
- 3-5 seconds minimum duration
- .wav format recommended

**Face:**
- Good lighting
- Face clearly visible and centered
- Natural expression (not forced)

### Interpreting Confidence

- **80%+**: Strong, reliable prediction
- **60-80%**: Good prediction with some uncertainty
- **<60%**: Mixed signals, check individual results

## 🛠️ Troubleshooting

### Import Errors
If you see import errors:
```bash
pip install deepface transformers torch librosa sounddevice
```

### Webcam Not Working
- Check browser permissions
- Allow camera access when prompted
- Try uploading image instead

### Slow Performance
- First run loads models (takes 10-30 seconds)
- Subsequent analyses are faster
- Consider analyzing fewer modalities

### Audio Upload Issues
- Ensure .wav format
- Check file isn't corrupted
- Try a different audio file

## 🔗 Advanced Usage

### Run on Different Port
```bash
streamlit run streamlit_app.py --server.port 8502
```

### Run in Headless Mode
```bash
streamlit run streamlit_app.py --server.headless true
```

### Configure Settings
Create `.streamlit/config.toml`:
```toml
[server]
port = 8501
headless = false

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
```

## 📸 Screenshots

### Main Interface
The app has three columns for each modality with clearly labeled input sections.

### Results Display
- Individual emotion boxes with color coding
- Confidence bars showing prediction strength
- Combined result in prominent display card

### Fusion Results
- Summary metrics for all modalities
- Final combined emotion with large emoji
- Confidence percentage and interpretation

## 🔄 Workflow Examples

### Customer Service Scenario
```
1. Paste chat transcript → "I'm satisfied with your service"
2. Upload call recording → Frustrated tone detected
3. Result: System detects ANGER (voice reveals true emotion!)
```

### Mental Health Check
```
1. Journal entry → "Feeling okay today"
2. Voice diary → Sad tone
3. Selfie → Neutral expression
4. Result: Mixed signals (60% confidence) - worth investigating
```

## 🎓 Learning Mode

Use the app to understand:
- How different modalities contribute
- When emotions are consistent vs. inconsistent
- Impact of fusion strategies
- Confidence score interpretation

## 📦 Deployment

### Deploy to Streamlit Cloud
1. Push code to GitHub
2. Go to share.streamlit.io
3. Connect repository
4. Deploy!

### Deploy to Heroku
```bash
# Create Procfile
web: streamlit run streamlit_app.py --server.port $PORT

# Deploy
heroku create
git push heroku main
```

## 🆘 Support

- Issues: Check MULTIMODAL_DETECTION.md
- Examples: See test_multimodal.py
- Architecture: Run `python system_architecture.py`

## ⭐ Next Steps

1. Try all three modalities
2. Experiment with fusion strategies
3. Test with different emotions
4. Share with others!

---

**Enjoy exploring multimodal emotion detection! 🎭**
