# Text Emotion Classification Feature

## Overview
Added text emotion classification capability to the Facial-Emotion-Detection-System using a pretrained BERT model from HuggingFace.

## Model Details
- **Model**: `j-hartmann/emotion-english-distilroberta-base`
- **Type**: DistilRoBERTa (lightweight BERT variant)
- **Training**: Fine-tuned on emotion classification task
- **Emotions Detected**: 
  - anger
  - disgust
  - fear
  - joy
  - neutral
  - sadness
  - surprise

## Implementation

### Function Signature
```python
def classify_text_emotion(text: str) -> str
```

### Features
- **Lazy Loading**: Model is loaded only when first called (saves memory)
- **Confidence Scores**: Returns emotion with confidence percentage
- **Simple API**: Just pass text, get emotion label back
- **Global Caching**: Model loaded once and reused across calls

### Usage Examples

#### Basic Usage
```python
from emotion_detection import classify_text_emotion

emotion = classify_text_emotion("I am so happy today!")
# Returns: 'joy'
```

#### With Multiple Texts
```python
texts = [
    "I'm really angry about this!",
    "This is wonderful news!",
    "I feel nothing about it."
]

for text in texts:
    emotion = classify_text_emotion(text)
    print(f"{text} -> {emotion}")
```

## Files Added/Modified

### Modified Files
1. **emotion_detection.py**
   - Added `classify_text_emotion()` function
   - Added transformers import
   - Added commented example usage section

2. **README.md**
   - Updated features section
   - Updated requirements
   - Updated installation instructions
   - Added text emotion classification usage examples

### New Files
1. **test_text_emotion.py**
   - Comprehensive test script with 10 sample texts
   - Shows emotion detection with confidence scores
   - Displays unique emotions found

2. **example_usage.py**
   - Simple usage examples
   - Demonstrates single and batch classification
   - Shows chatbot integration example

## Dependencies Added
```bash
pip install transformers torch
```

## Performance Notes
- **First Call**: ~2-5 seconds (downloads and loads model)
- **Subsequent Calls**: ~100-500ms per text
- **Model Size**: ~310MB (downloaded once, cached locally)
- **Memory**: ~500MB RAM when loaded

## Testing
Run the test script to see the function in action:
```bash
python test_text_emotion.py
```

Expected output format:
```
Text: 'I am so happy today!'
  -> Emotion: joy (confidence: 95.23%)

Text: 'This makes me really angry.'
  -> Emotion: anger (confidence: 98.47%)
```

## Alternative Models
The code can easily be modified to use other models:

- **nlptown/bert-base-multilingual-uncased-sentiment**: For sentiment (1-5 stars)
- **bhadresh-savani/distilbert-base-uncased-emotion**: Another emotion classifier
- **cardiffnlp/twitter-roberta-base-emotion**: Trained on Twitter data

To switch models, change the model name in the pipeline:
```python
text_emotion_classifier = pipeline(
    "text-classification",
    model="your-model-name-here",
    return_all_scores=False
)
```
