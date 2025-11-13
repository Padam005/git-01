"""
Test script for text emotion classification using BERT model.
This demonstrates the classify_text_emotion function.
"""

from transformers import pipeline

# Initialize text emotion classifier
print("Loading text emotion classification model...")
text_emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=False
)

def classify_text_emotion(text):
    """
    Classify the emotion of a given text input using a pretrained BERT model.
    
    Args:
        text (str): Input text to classify
        
    Returns:
        str: Predicted emotion label (e.g., 'happy', 'sad', 'angry', 'neutral', etc.)
    """
    # Get prediction
    result = text_emotion_classifier(text)[0]
    emotion = result['label'].lower()
    confidence = result['score']
    
    print(f"Text: '{text}'")
    print(f"  -> Emotion: {emotion} (confidence: {confidence:.2%})")
    print()
    
    return emotion

if __name__ == "__main__":
    # Test the text emotion classifier with various examples
    test_texts = [
        "I am so happy today!",
        "This makes me really angry.",
        "I feel sad and lonely.",
        "The weather is fine.",
        "I love this amazing day!",
        "I'm feeling anxious about the exam.",
        "What a surprise! I didn't expect that.",
        "I'm disgusted by this behavior.",
        "Everything is just okay, nothing special.",
        "I'm afraid of what might happen."
    ]
    
    print("\n" + "="*70)
    print("Testing Text Emotion Classification")
    print("Model: j-hartmann/emotion-english-distilroberta-base")
    print("="*70 + "\n")
    
    emotions_found = []
    for text in test_texts:
        emotion = classify_text_emotion(text)
        emotions_found.append(emotion)
    
    print("="*70)
    print(f"Unique emotions detected: {set(emotions_found)}")
    print("="*70)
