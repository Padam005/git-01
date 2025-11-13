import os
# Set TensorFlow as backend for transformers to avoid torch/torchvision issues
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

import cv2
from deepface import DeepFace
from transformers import pipeline

# Optional: Import voice emotion detection
try:
    from voice_emotion_detection import VoiceEmotionDetector
    VOICE_DETECTION_AVAILABLE = True
except ImportError:
    VOICE_DETECTION_AVAILABLE = False

# Initialize text emotion classifier
text_emotion_classifier = None
voice_emotion_detector = None

def classify_text_emotion(text):
    """
    Classify the emotion of a given text input using a pretrained BERT model.
    
    Args:
        text (str): Input text to classify
        
    Returns:
        str: Predicted emotion label (e.g., 'happy', 'sad', 'angry', 'neutral', etc.)
    """
    global text_emotion_classifier
    
    # Lazy load the model to avoid loading if not used
    if text_emotion_classifier is None:
        print("Loading text emotion classification model...")
        text_emotion_classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            return_all_scores=False
        )
    
    # Get prediction
    result = text_emotion_classifier(text)[0]
    emotion = result['label'].lower()
    confidence = result['score']
    
    print(f"Text: '{text}' -> Emotion: {emotion} (confidence: {confidence:.2f})")
    
    return emotion


def classify_voice_emotion(audio_file):
    """
    Classify the emotion of a given audio file using MFCC features.
    
    Args:
        audio_file (str): Path to audio file (.wav)
        
    Returns:
        str: Predicted emotion label (e.g., 'happy', 'sad', 'angry', 'neutral', etc.)
    """
    global voice_emotion_detector
    
    if not VOICE_DETECTION_AVAILABLE:
        print("Voice emotion detection not available. Install dependencies:")
        print("pip install librosa sounddevice soundfile scipy")
        return "unavailable"
    
    # Lazy load the detector
    if voice_emotion_detector is None:
        print("Initializing voice emotion detector...")
        voice_emotion_detector = VoiceEmotionDetector(model_type='mfcc_based')
    
    # Classify emotion
    emotion = voice_emotion_detector.classify_audio_emotion(audio_file)
    
    return emotion


def record_and_classify_voice(duration=5):
    """
    Record audio from microphone and classify emotion.
    
    Args:
        duration (int): Recording duration in seconds
        
    Returns:
        str: Predicted emotion label
    """
    global voice_emotion_detector
    
    if not VOICE_DETECTION_AVAILABLE:
        print("Voice emotion detection not available. Install dependencies:")
        print("pip install librosa sounddevice soundfile scipy")
        return "unavailable"
    
    # Lazy load the detector
    if voice_emotion_detector is None:
        print("Initializing voice emotion detector...")
        voice_emotion_detector = VoiceEmotionDetector(model_type='mfcc_based')
    
    # Record and classify
    audio_file = voice_emotion_detector.record_audio(duration=duration)
    emotion = voice_emotion_detector.classify_audio_emotion(audio_file)
    
    return emotion


def run_webcam_demo():
    """
    Run webcam facial emotion detection demo.
    Call this function to start the webcam demo.
    """
    # Load video from webcam
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        # Analyze emotion
        results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        # Display emotion on frame
        emotion = results[0]['dominant_emotion']
        cv2.putText(frame, f'Emotion: {emotion}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("Emotion Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Only run demo if this file is executed directly
    print("Starting webcam emotion detection demo...")
    print("Press 'q' to quit")
    run_webcam_demo()

