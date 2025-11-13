"""
Advanced Voice Emotion Detection using CNN
This module uses a simple CNN model to classify emotions from MFCC features.
"""

import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class SimpleCNN(nn.Module):
    """
    Simple CNN model for audio emotion classification.
    """
    
    def __init__(self, num_emotions=7):
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 5 * 5, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_emotions)
        
        # Dropout
        self.dropout = nn.Dropout(0.5)
        
        # Activation
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        # Conv layers
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        
        # Flatten
        x = x.view(-1, 128 * 5 * 5)
        
        # FC layers
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x


class CNNVoiceEmotionDetector:
    """
    Voice emotion detector using CNN on MFCC spectrograms.
    """
    
    def __init__(self):
        self.sample_rate = 22050
        self.duration = 3  # seconds
        self.n_mfcc = 40
        self.emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise']
        
        if TORCH_AVAILABLE:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = SimpleCNN(num_emotions=len(self.emotion_labels))
            self.model.to(self.device)
            self.model.eval()
            print(f"CNN Model initialized on {self.device}")
        else:
            print("PyTorch not available. Install with: pip install torch")
            self.model = None
    
    def extract_mfcc_spectrogram(self, audio_file):
        """
        Extract MFCC spectrogram from audio file.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            np.ndarray: MFCC spectrogram (40 x time_steps)
        """
        # Load audio
        audio, sr = librosa.load(audio_file, sr=self.sample_rate, duration=self.duration)
        
        # Pad or trim to fixed length
        target_length = self.sample_rate * self.duration
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
        else:
            audio = audio[:target_length]
        
        # Extract MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc)
        
        # Normalize
        mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)
        
        return mfcc
    
    def predict_emotion(self, audio_file):
        """
        Predict emotion from audio file using CNN.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            str: Predicted emotion label
        """
        if self.model is None:
            # Fallback to simple rule-based prediction
            return self._simple_prediction(audio_file)
        
        # Extract features
        mfcc = self.extract_mfcc_spectrogram(audio_file)
        
        # Resize to fixed size (40 x 40) for CNN
        from scipy.ndimage import zoom
        if mfcc.shape[1] != 40:
            zoom_factor = 40 / mfcc.shape[1]
            mfcc = zoom(mfcc, (1, zoom_factor))
        
        # Prepare input
        mfcc_tensor = torch.FloatTensor(mfcc).unsqueeze(0).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(mfcc_tensor)
            probabilities = torch.softmax(output, dim=1)
            predicted_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_idx].item()
        
        emotion = self.emotion_labels[predicted_idx]
        print(f"Predicted: {emotion} (confidence: {confidence:.2%})")
        
        return emotion
    
    def _simple_prediction(self, audio_file):
        """
        Simple rule-based prediction when CNN is not available.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            str: Predicted emotion
        """
        # Load audio
        audio, sr = librosa.load(audio_file, sr=self.sample_rate)
        
        # Extract features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)
        
        # Calculate statistics
        mfcc_mean = np.mean(mfcc)
        mfcc_std = np.std(mfcc)
        centroid_mean = np.mean(spectral_centroid)
        zcr_mean = np.mean(zero_crossing_rate)
        energy = np.sum(audio ** 2) / len(audio)
        
        # Simple heuristic rules
        if energy > 0.05 and zcr_mean > 0.1:
            return 'angry'
        elif energy < 0.01:
            return 'sad'
        elif centroid_mean > 2000 and mfcc_std > 10:
            return 'happy'
        elif mfcc_std < 5:
            return 'neutral'
        else:
            return 'neutral'
    
    def record_audio(self, duration=3, output_file='voice_input.wav'):
        """
        Record audio from microphone.
        
        Args:
            duration (int): Recording duration in seconds
            output_file (str): Output file path
            
        Returns:
            str: Path to saved audio file
        """
        print(f"Recording for {duration} seconds... Speak now!")
        
        audio_data = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        
        print("Recording complete!")
        sf.write(output_file, audio_data, self.sample_rate)
        print(f"Audio saved to {output_file}")
        
        return output_file


# Convenience function
def classify_voice_emotion(audio_file):
    """
    Classify emotion from audio file.
    
    Args:
        audio_file (str): Path to .wav file
        
    Returns:
        str: Predicted emotion
    """
    detector = CNNVoiceEmotionDetector()
    emotion = detector.predict_emotion(audio_file)
    return emotion


if __name__ == "__main__":
    print("="*70)
    print("CNN-based Voice Emotion Detection")
    print("="*70)
    
    detector = CNNVoiceEmotionDetector()
    
    print("\nNote: This uses a randomly initialized CNN model.")
    print("For production use, train the model on a dataset like RAVDESS or TESS.")
    print()
    
    choice = input("Choose option:\n1. Record audio\n2. Load audio file\nEnter (1 or 2): ").strip()
    
    if choice == '1':
        duration = int(input("Enter duration in seconds (default 3): ") or "3")
        audio_file = detector.record_audio(duration=duration)
        emotion = detector.predict_emotion(audio_file)
        print(f"\n✓ Detected Emotion: {emotion}")
    
    elif choice == '2':
        file_path = input("Enter path to .wav file: ").strip()
        if file_path:
            emotion = detector.predict_emotion(file_path)
            print(f"\n✓ Detected Emotion: {emotion}")
    
    print("\n" + "="*70)
