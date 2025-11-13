"""
Voice Emotion Detection Module
Supports recording audio, loading audio files, and predicting emotions from speech.
"""

import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
from scipy.io.wavfile import write
import os
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Try to import speech emotion recognition model
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class VoiceEmotionDetector:
    """
    Voice emotion detection using MFCC features and pretrained models.
    """
    
    def __init__(self, model_type='huggingface'):
        """
        Initialize the voice emotion detector.
        
        Args:
            model_type (str): Type of model to use ('huggingface' or 'mfcc_based')
        """
        self.model_type = model_type
        self.emotion_classifier = None
        self.sample_rate = 16000  # Standard sample rate for speech
        
        if model_type == 'huggingface' and TRANSFORMERS_AVAILABLE:
            self._load_huggingface_model()
        else:
            print("Using MFCC-based emotion detection (simpler approach)")
    
    def _load_huggingface_model(self):
        """Load pretrained speech emotion recognition model from HuggingFace."""
        print("Loading speech emotion recognition model...")
        try:
            # Using a pretrained audio classification model
            # Alternative models: "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
            self.emotion_classifier = pipeline(
                "audio-classification",
                model="superb/hubert-large-superb-er"
            )
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading HuggingFace model: {e}")
            print("Falling back to MFCC-based detection")
            self.model_type = 'mfcc_based'
    
    def record_audio(self, duration=5, output_file='recorded_audio.wav'):
        """
        Record audio from microphone.
        
        Args:
            duration (int): Recording duration in seconds
            output_file (str): Path to save the recorded audio
            
        Returns:
            str: Path to the saved audio file
        """
        print(f"Recording for {duration} seconds... Speak now!")
        
        # Record audio
        audio_data = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()  # Wait until recording is finished
        
        print("Recording complete!")
        
        # Save to file
        sf.write(output_file, audio_data, self.sample_rate)
        print(f"Audio saved to {output_file}")
        
        return output_file
    
    def extract_mfcc_features(self, audio_file):
        """
        Extract MFCC features from audio file.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            np.ndarray: MFCC features
        """
        # Load audio file
        audio, sr = librosa.load(audio_file, sr=self.sample_rate)
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        
        # Calculate statistics
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        
        # Combine features
        features = np.concatenate([mfcc_mean, mfcc_std])
        
        return features
    
    def predict_emotion_mfcc(self, features):
        """
        Predict emotion based on MFCC features using a simple heuristic approach.
        Note: This is a simplified approach. For production, use a trained model.
        
        Args:
            features (np.ndarray): MFCC features
            
        Returns:
            str: Predicted emotion label
        """
        # Simple heuristic based on feature statistics
        # In production, replace this with a trained ML model
        
        mean_val = np.mean(features)
        std_val = np.std(features)
        energy = np.sum(np.abs(features))
        
        # Simple rule-based classification (placeholder)
        if energy > 50 and std_val > 15:
            return 'angry'
        elif energy < 20:
            return 'sad'
        elif mean_val > 10:
            return 'happy'
        else:
            return 'neutral'
    
    def predict_emotion_huggingface(self, audio_file):
        """
        Predict emotion using HuggingFace pretrained model.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            str: Predicted emotion label
        """
        if self.emotion_classifier is None:
            raise ValueError("HuggingFace model not loaded")
        
        # Get prediction
        result = self.emotion_classifier(audio_file)[0]
        
        # Map model output to standard emotion labels
        emotion_mapping = {
            'neu': 'neutral',
            'hap': 'happy',
            'ang': 'angry',
            'sad': 'sad',
            'exc': 'excited',
            'fru': 'frustrated',
            'fear': 'fear',
            'surprise': 'surprise'
        }
        
        raw_emotion = result['label'].lower()
        confidence = result['score']
        
        # Try to map to standard emotions
        for key, value in emotion_mapping.items():
            if key in raw_emotion:
                emotion = value
                break
        else:
            emotion = raw_emotion
        
        print(f"Predicted emotion: {emotion} (confidence: {confidence:.2%})")
        
        return emotion
    
    def classify_audio_emotion(self, audio_file):
        """
        Main function to classify emotion from audio file.
        
        Args:
            audio_file (str): Path to audio file (.wav)
            
        Returns:
            str: Predicted emotion label
        """
        if not os.path.exists(audio_file):
            raise FileNotFoundError(f"Audio file not found: {audio_file}")
        
        print(f"Analyzing audio file: {audio_file}")
        
        if self.model_type == 'huggingface' and self.emotion_classifier is not None:
            # Use HuggingFace model
            emotion = self.predict_emotion_huggingface(audio_file)
        else:
            # Use MFCC-based approach
            print("Extracting MFCC features...")
            features = self.extract_mfcc_features(audio_file)
            emotion = self.predict_emotion_mfcc(features)
            print(f"Predicted emotion: {emotion}")
        
        return emotion


# Convenience functions
def record_and_predict_emotion(duration=5, model_type='huggingface'):
    """
    Record audio and predict emotion.
    
    Args:
        duration (int): Recording duration in seconds
        model_type (str): Model type to use
        
    Returns:
        str: Predicted emotion
    """
    detector = VoiceEmotionDetector(model_type=model_type)
    audio_file = detector.record_audio(duration=duration)
    emotion = detector.classify_audio_emotion(audio_file)
    return emotion


def predict_emotion_from_file(audio_file, model_type='huggingface'):
    """
    Predict emotion from an existing audio file.
    
    Args:
        audio_file (str): Path to audio file
        model_type (str): Model type to use
        
    Returns:
        str: Predicted emotion
    """
    detector = VoiceEmotionDetector(model_type=model_type)
    emotion = detector.classify_audio_emotion(audio_file)
    return emotion


if __name__ == "__main__":
    print("="*70)
    print("Voice Emotion Detection Demo")
    print("="*70)
    
    # Example 1: Record and predict
    print("\nExample 1: Record audio and predict emotion")
    print("-" * 70)
    choice = input("Do you want to record audio? (yes/no): ").strip().lower()
    
    if choice == 'yes':
        duration = int(input("Enter recording duration in seconds (default 5): ") or "5")
        emotion = record_and_predict_emotion(duration=duration, model_type='mfcc_based')
        print(f"\nDetected Emotion: {emotion}")
    
    # Example 2: Load from file
    print("\n\nExample 2: Load audio file and predict emotion")
    print("-" * 70)
    file_path = input("Enter path to .wav file (or press Enter to skip): ").strip()
    
    if file_path and os.path.exists(file_path):
        emotion = predict_emotion_from_file(file_path, model_type='mfcc_based')
        print(f"\nDetected Emotion: {emotion}")
    
    print("\n" + "="*70)
