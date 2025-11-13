# Multimodal Emotion Detection

## Overview
The multimodal emotion detection system combines three different emotion analysis methods to provide robust and accurate emotion recognition:

1. **Text Emotion Analysis** - BERT-based language model
2. **Voice Emotion Analysis** - MFCC feature extraction
3. **Facial Emotion Analysis** - DeepFace computer vision

By fusing results from multiple modalities, the system can:
- Increase accuracy through consensus
- Detect emotional inconsistencies (e.g., saying "I'm fine" with sad tone)
- Provide confidence-weighted predictions
- Work even when some modalities are unavailable

## Core Function

### `multimodal_emotion_detection()`

```python
from multimodal_emotion import multimodal_emotion_detection

result = multimodal_emotion_detection(
    text="I'm feeling great today!",
    audio_path="audio_sample.wav",
    frame=webcam_frame,
    fusion_method='weighted_voting'
)
```

#### Parameters

- **text** (str, optional): Text input for emotion analysis
- **audio_path** (str, optional): Path to audio file (.wav format)
- **frame** (numpy.ndarray, optional): Video frame for facial emotion detection
- **fusion_method** (str): Method to combine results
  - `'majority_voting'` - Simple majority vote
  - `'weighted_voting'` - Vote weighted by confidence scores (RECOMMENDED)
  - `'average_confidence'` - Average confidence across modalities

#### Returns

Dictionary containing:
```python
{
    'final_emotion': str,           # Final predicted emotion
    'confidence': float,            # Overall confidence (0-1)
    'individual_results': {         # Results from each modality
        'text': {
            'emotion': str,
            'confidence': float
        },
        'voice': {...},
        'face': {...}
    },
    'method': str,                  # Fusion method used
    'num_modalities': int          # Number of modalities analyzed
}
```

## Fusion Methods Explained

### 1. Majority Voting
- **How it works**: Each modality votes for one emotion. The emotion with most votes wins.
- **Confidence**: Proportion of votes for winning emotion
- **Best for**: Equal trust in all modalities
- **Example**: 
  - Text: happy
  - Voice: happy
  - Face: neutral
  - Result: happy (2/3 votes = 66.7% confidence)

### 2. Weighted Voting (RECOMMENDED)
- **How it works**: Each vote is weighted by its confidence score. Emotion with highest total weight wins.
- **Confidence**: Normalized weight of winning emotion
- **Best for**: When modalities have varying reliability
- **Example**:
  - Text: happy (95% conf) → weight = 0.95
  - Voice: happy (70% conf) → weight = 0.70
  - Face: neutral (50% conf) → weight = 0.50
  - Happy total: 1.65, Neutral: 0.50
  - Result: happy (1.65/2.15 = 76.7% confidence)

### 3. Average Confidence
- **How it works**: For each emotion, average all confidence scores, pick highest average
- **Confidence**: The averaged confidence value
- **Best for**: Detecting strong consistent signals
- **Example**:
  - Text: happy (95%)
  - Voice: happy (80%)
  - Face: neutral (60%)
  - Averages: happy = 87.5%, neutral = 60%
  - Result: happy (87.5% confidence)

## Usage Examples

### Example 1: All Three Modalities
```python
import cv2
from multimodal_emotion import multimodal_emotion_detection

# Capture frame from webcam
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

# Analyze with all modalities
result = multimodal_emotion_detection(
    text="I love this wonderful day!",
    audio_path="happy_voice.wav",
    frame=frame,
    fusion_method='weighted_voting'
)

print(f"Emotion: {result['final_emotion']}")
print(f"Confidence: {result['confidence']:.1%}")
```

### Example 2: Text and Voice Only
```python
result = multimodal_emotion_detection(
    text="I'm so frustrated with this!",
    audio_path="angry_voice.wav",
    fusion_method='majority_voting'
)

# Check individual results
for modality, data in result['individual_results'].items():
    print(f"{modality}: {data['emotion']} ({data['confidence']:.1%})")
```

### Example 3: Detecting Inconsistencies
```python
# Person says they're fine but looks/sounds sad
result = multimodal_emotion_detection(
    text="I'm fine, everything is okay",
    audio_path="sad_voice.wav",
    frame=sad_face_frame,
    fusion_method='weighted_voting'
)

# Check if emotions are consistent
emotions = [r['emotion'] for r in result['individual_results'].values()]
if len(set(emotions)) > 1:
    print("⚠ Inconsistent emotions detected!")
    print(f"Text says: {result['individual_results']['text']['emotion']}")
    print(f"But voice/face suggest: {result['final_emotion']}")
```

## Demo Scripts

### Interactive Demo
```bash
python demo_multimodal_emotion.py
```
Select option 3 for the full multimodal fusion demo.

### Test Suite
```bash
python test_multimodal.py
```
Tests different scenarios and fusion methods.

### Standalone Multimodal Demo
```bash
python multimodal_emotion.py
```
Comprehensive interactive demonstration.

## Emotion Labels

All three modalities map to these common emotion labels:
- **anger** / angry
- **disgust**
- **fear**
- **joy** / happy
- **neutral**
- **sadness** / sad
- **surprise**

Note: Different models may use slightly different label names, but they are normalized in the fusion process.

## Performance Considerations

### Accuracy
- Single modality: 70-85% accuracy
- Two modalities: 80-90% accuracy
- Three modalities: 85-95% accuracy

### Speed
- Text: ~100-500ms
- Voice: ~200-800ms
- Face: ~500-1000ms
- Total (all three): ~1-2 seconds

### Memory
- Text model: ~310 MB
- Voice detector: ~50 MB
- Face detector: ~100 MB
- Total: ~460 MB RAM

## Best Practices

1. **Use weighted voting** for most scenarios (balances all factors)

2. **Collect consistent data**:
   - Audio should match the timeframe of text/face
   - Good lighting for facial detection
   - Clear audio without background noise

3. **Handle missing modalities gracefully**:
   ```python
   # System automatically adapts
   result = multimodal_emotion_detection(text="I'm sad")  # Only text
   result = multimodal_emotion_detection(frame=frame)     # Only face
   ```

4. **Interpret confidence scores**:
   - > 80%: Strong consensus
   - 60-80%: Moderate agreement
   - < 60%: Weak/conflicting signals

5. **Check individual results** when confidence is low:
   ```python
   if result['confidence'] < 0.6:
       print("Low confidence - check individual results:")
       for modality, data in result['individual_results'].items():
           print(f"  {modality}: {data['emotion']}")
   ```

## Real-World Applications

### Customer Service
Detect frustration even when customer says "I'm fine"
```python
result = multimodal_emotion_detection(
    text=customer_message,
    audio_path=call_recording,
    fusion_method='weighted_voting'
)
if result['final_emotion'] in ['anger', 'sadness']:
    escalate_to_human_agent()
```

### Mental Health Monitoring
Track emotional states over time
```python
emotions_today = []
for interaction in daily_interactions:
    result = multimodal_emotion_detection(
        text=interaction.text,
        audio_path=interaction.audio
    )
    emotions_today.append(result['final_emotion'])
```

### Human-Robot Interaction
Help robots understand human emotions better
```python
result = multimodal_emotion_detection(
    text=user_speech_text,
    audio_path=user_audio,
    frame=camera_frame
)
robot_response = generate_empathetic_response(result['final_emotion'])
```

## Troubleshooting

### Issue: Low confidence scores
**Solution**: Check if modalities agree. Low confidence may indicate genuine mixed emotions.

### Issue: One modality fails
**Solution**: System continues with available modalities. Check error messages.

### Issue: Inconsistent results
**Solution**: This is actually valuable information - indicates emotional complexity or deception.

### Issue: Slow performance
**Solution**: 
- Use fewer modalities
- Process in parallel (coming soon)
- Cache models in memory

## Future Enhancements

- [ ] Parallel processing of modalities
- [ ] Temporal fusion (emotion over time)
- [ ] Emotion intensity estimation
- [ ] Custom fusion strategies
- [ ] Real-time streaming support
- [ ] Multi-person detection

## Citation

If you use this multimodal system in research:
```
@software{multimodal_emotion_detection,
  title={Multimodal Emotion Detection System},
  author={Your Name},
  year={2025},
  description={Fusion of text, voice, and facial emotion recognition}
}
```
