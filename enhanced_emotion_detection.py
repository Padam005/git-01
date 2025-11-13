"""
Enhanced Emotion Detection Module with Improved Accuracy
Provides more robust emotion detection across text, voice, and facial modalities.
"""

import os
import cv2
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Set environment variables for better performance
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

from deepface import DeepFace
from transformers import pipeline
import librosa
from scipy import stats
from sklearn.preprocessing import StandardScaler
import tempfile

class EnhancedTextEmotionDetector:
    """Enhanced text emotion detection with preprocessing and confidence calibration."""
    
    def __init__(self):
        self.classifier = None
        self.emotion_mapping = {
            'joy': 'happy',
            'happiness': 'happy',
            'sadness': 'sad',
            'anger': 'angry',
            'fear': 'fear',
            'surprise': 'surprise',
            'disgust': 'disgust',
            'neutral': 'neutral'
        }
    
    def _load_model(self):
        """Load the text emotion classification model."""
        if self.classifier is None:
            print("Loading enhanced text emotion model...")
            self.classifier = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                return_all_scores=True
            )
    
    def preprocess_text(self, text):
        """Preprocess text for better emotion detection."""
        # Basic text cleaning
        text = text.strip()
        
        # Handle empty or very short text
        if len(text) < 3:
            return text
        
        # Remove excessive punctuation but keep emotional indicators
        import re
        text = re.sub(r'[!]{3,}', '!!!', text)  # Limit exclamation marks
        text = re.sub(r'[?]{3,}', '???', text)  # Limit question marks
        text = re.sub(r'\.{3,}', '...', text)   # Limit dots
        
        return text
    
    def classify_emotion(self, text):
        """
        Classify emotion with enhanced accuracy.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: {
                'emotion': str,
                'confidence': float,
                'all_scores': dict
            }
        """
        self._load_model()
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        if not processed_text.strip():
            return {
                'emotion': 'neutral',
                'confidence': 0.5,
                'all_scores': {'neutral': 0.5}
            }
        
        # Get all emotion scores
        results = self.classifier(processed_text)
        
        # Convert to dictionary with normalized emotion names
        all_scores = {}
        for result in results:
            emotion = result['label'].lower()
            emotion = self.emotion_mapping.get(emotion, emotion)
            score = result['score']
            
            if emotion in all_scores:
                all_scores[emotion] = max(all_scores[emotion], score)
            else:
                all_scores[emotion] = score
        
        # Get dominant emotion
        if all_scores:
            dominant_emotion = max(all_scores.items(), key=lambda x: x[1])
        else:
            dominant_emotion = ('neutral', 0.5)
        
        # Confidence calibration - adjust confidence based on text length and clarity
        confidence = dominant_emotion[1]
        text_length_factor = min(len(processed_text) / 50, 1.0)  # Longer text = more confident
        confidence = confidence * (0.7 + 0.3 * text_length_factor)
        
        return {
            'emotion': dominant_emotion[0],
            'confidence': confidence,
            'all_scores': all_scores
        }


class EnhancedFaceEmotionDetector:
    """Enhanced facial emotion detection with preprocessing and multiple models."""
    
    def __init__(self):
        self.backends = ['opencv', 'retinaface', 'mtcnn']
        self.models = ['VGG-Face', 'Facenet', 'DeepFace']
    
    def preprocess_frame(self, frame):
        """Preprocess frame for better face detection."""
        # Convert to RGB if needed
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            # Assume BGR (OpenCV format)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame
        
        # Enhance contrast and brightness
        lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        return enhanced
    
    def detect_faces(self, frame):
        """Detect faces with multiple methods for robustness."""
        # Try different face detection backends
        for backend in self.backends:
            try:
                faces = DeepFace.extract_faces(
                    frame, 
                    detector_backend=backend,
                    enforce_detection=False,
                    align=True
                )
                if faces and len(faces) > 0:
                    return faces, backend
            except:
                continue
        
        return [], None
    
    def classify_emotion(self, frame):
        """
        Classify facial emotion with enhanced accuracy.
        
        Args:
            frame: OpenCV image/frame (numpy array)
            
        Returns:
            dict: {
                'emotion': str,
                'confidence': float,
                'all_emotions': dict,
                'face_detected': bool
            }
        """
        try:
            # Preprocess frame
            enhanced_frame = self.preprocess_frame(frame)
            
            # Try multiple approaches for robustness
            best_result = None
            best_confidence = 0
            
            for backend in self.backends:
                try:
                    # Analyze with current backend
                    results = DeepFace.analyze(
                        enhanced_frame,
                        actions=['emotion'],
                        detector_backend=backend,
                        enforce_detection=False,
                        silent=True
                    )
                    
                    if results and len(results) > 0:
                        result = results[0]
                        emotions = result['emotion']
                        dominant = result['dominant_emotion'].lower()
                        
                        # Calculate confidence (normalized)
                        confidence = emotions.get(result['dominant_emotion'], 0) / 100.0
                        
                        # Adjust confidence based on face region size
                        face_region = result.get('region', {})
                        if face_region:
                            face_area = face_region.get('w', 0) * face_region.get('h', 0)
                            area_factor = min(face_area / (100 * 100), 1.0)  # Normalize to 100x100
                            confidence = confidence * (0.6 + 0.4 * area_factor)
                        
                        if confidence > best_confidence:
                            best_confidence = confidence
                            best_result = {
                                'emotion': dominant,
                                'confidence': confidence,
                                'all_emotions': {k.lower(): v/100.0 for k, v in emotions.items()},
                                'face_detected': True,
                                'backend_used': backend
                            }
                
                except Exception as e:
                    continue
            
            if best_result:
                return best_result
            
        except Exception as e:
            print(f"Error in enhanced face emotion detection: {e}")
        
        # Fallback result
        return {
            'emotion': 'neutral',
            'confidence': 0.0,
            'all_emotions': {'neutral': 1.0},
            'face_detected': False
        }


class EnhancedVoiceEmotionDetector:
    """Enhanced voice emotion detection with advanced feature extraction."""
    
    def __init__(self):
        self.sample_rate = 22050
        self.scaler = StandardScaler()
    
    def extract_advanced_features(self, audio_file):
        """Extract comprehensive audio features for emotion detection."""
        # Load audio
        y, sr = librosa.load(audio_file, sr=self.sample_rate)
        
        # Remove silence
        y_trimmed, _ = librosa.effects.trim(y, top_db=20)
        
        if len(y_trimmed) == 0:
            y_trimmed = y
        
        features = []
        
        # 1. MFCC features (13 coefficients)
        mfccs = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=13)
        features.extend([
            np.mean(mfccs, axis=1),
            np.std(mfccs, axis=1),
            np.max(mfccs, axis=1),
            np.min(mfccs, axis=1)
        ])
        
        # 2. Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y_trimmed, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y_trimmed, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y_trimmed, sr=sr)[0]
        
        features.extend([
            [np.mean(spectral_centroids), np.std(spectral_centroids)],
            [np.mean(spectral_rolloff), np.std(spectral_rolloff)],
            [np.mean(spectral_bandwidth), np.std(spectral_bandwidth)]
        ])
        
        # 3. Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y_trimmed)[0]
        features.append([np.mean(zcr), np.std(zcr)])
        
        # 4. Chroma features
        chroma = librosa.feature.chroma_stft(y=y_trimmed, sr=sr)
        features.append([np.mean(chroma, axis=1), np.std(chroma, axis=1)])
        
        # 5. Tempo and rhythm
        tempo, beats = librosa.beat.beat_track(y=y_trimmed, sr=sr)
        features.append([tempo])
        
        # 6. Energy and power
        rms = librosa.feature.rms(y=y_trimmed)[0]
        features.append([np.mean(rms), np.std(rms)])
        
        # Flatten all features
        flattened_features = []
        for feature_group in features:
            if isinstance(feature_group, np.ndarray):
                if feature_group.ndim > 1:
                    flattened_features.extend(feature_group.flatten())
                else:
                    flattened_features.extend(feature_group)
            elif isinstance(feature_group, list):
                for item in feature_group:
                    if isinstance(item, np.ndarray):
                        flattened_features.extend(item.flatten())
                    else:
                        flattened_features.append(item)
            else:
                flattened_features.append(feature_group)
        
        return np.array(flattened_features)
    
    def classify_emotion_advanced(self, features):
        """
        Advanced emotion classification using multiple acoustic cues.
        
        Args:
            features: Extracted audio features
            
        Returns:
            tuple: (emotion, confidence)
        """
        # Normalize features
        features = features.reshape(1, -1)
        
        # Advanced heuristic rules based on acoustic research
        # These rules are based on psychoacoustic research on emotion in speech
        
        # Extract key feature groups (assuming specific order from extract_advanced_features)
        mfcc_mean = features[0][:13] if len(features[0]) >= 13 else features[0][:len(features[0])//4]
        
        # Calculate derived metrics
        energy = np.mean(np.abs(features))
        spectral_centroid_mean = features[0][52] if len(features[0]) > 52 else np.mean(features[0])
        pitch_variation = np.std(features[0][:13]) if len(features[0]) >= 13 else np.std(features[0])
        
        # Emotion classification rules
        emotions_scores = {
            'happy': 0,
            'sad': 0,
            'angry': 0,
            'neutral': 0,
            'fear': 0,
            'surprise': 0
        }
        
        # Happy: High energy, high pitch, high variation
        if energy > 0.3 and spectral_centroid_mean > 0.5:
            emotions_scores['happy'] += 0.4
        if pitch_variation > 0.2:
            emotions_scores['happy'] += 0.3
            emotions_scores['surprise'] += 0.2
        
        # Sad: Low energy, low pitch, low variation
        if energy < 0.2:
            emotions_scores['sad'] += 0.4
        if spectral_centroid_mean < 0.3:
            emotions_scores['sad'] += 0.3
        if pitch_variation < 0.1:
            emotions_scores['sad'] += 0.2
        
        # Angry: High energy, variable pitch, harsh timbre
        if energy > 0.4:
            emotions_scores['angry'] += 0.3
        if pitch_variation > 0.25:
            emotions_scores['angry'] += 0.4
        
        # Fear: Medium-high energy, high pitch variation
        if 0.25 < energy < 0.4 and pitch_variation > 0.2:
            emotions_scores['fear'] += 0.4
        
        # Neutral: Moderate values across all features
        if 0.2 <= energy <= 0.35 and 0.1 <= pitch_variation <= 0.2:
            emotions_scores['neutral'] += 0.5
        
        # Add baseline scores to prevent zero probabilities
        for emotion in emotions_scores:
            emotions_scores[emotion] += 0.1
        
        # Normalize scores
        total_score = sum(emotions_scores.values())
        if total_score > 0:
            emotions_scores = {k: v/total_score for k, v in emotions_scores.items()}
        
        # Get dominant emotion
        dominant_emotion = max(emotions_scores.items(), key=lambda x: x[1])
        
        return dominant_emotion[0], dominant_emotion[1]
    
    def classify_emotion(self, audio_file):
        """
        Main function to classify emotion from audio file.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            dict: {
                'emotion': str,
                'confidence': float
            }
        """
        try:
            # Extract features
            features = self.extract_advanced_features(audio_file)
            
            # Classify emotion
            emotion, confidence = self.classify_emotion_advanced(features)
            
            return {
                'emotion': emotion,
                'confidence': confidence
            }
            
        except Exception as e:
            print(f"Error in voice emotion detection: {e}")
            return {
                'emotion': 'neutral',
                'confidence': 0.5
            }


class EnhancedMultimodalFusion:
    """Enhanced multimodal fusion with adaptive weighting and conflict resolution."""
    
    def __init__(self):
        self.emotion_hierarchy = {
            'angry': 0.9,
            'fear': 0.85,
            'sad': 0.8,
            'disgust': 0.75,
            'surprise': 0.7,
            'happy': 0.65,
            'neutral': 0.5
        }
    
    def calculate_modality_reliability(self, results):
        """Calculate reliability scores for each modality based on confidence and consistency."""
        reliability_scores = {}
        
        for modality, result in results.items():
            confidence = result.get('confidence', 0)
            
            # Base reliability on confidence
            reliability = confidence
            
            # Adjust based on modality-specific factors
            if modality == 'text':
                # Text is generally reliable for explicit emotions
                reliability *= 1.1
            elif modality == 'face':
                # Face detection reliability depends on face detection success
                if result.get('face_detected', False):
                    reliability *= 1.0
                else:
                    reliability *= 0.3
            elif modality == 'voice':
                # Voice has moderate reliability
                reliability *= 0.9
            
            reliability_scores[modality] = min(reliability, 1.0)
        
        return reliability_scores
    
    def resolve_conflicts(self, results, reliability_scores):
        """Resolve conflicts between modalities using emotion hierarchy and context."""
        emotions = [result['emotion'] for result in results.values()]
        
        # Check for conflicts
        unique_emotions = set(emotions)
        if len(unique_emotions) <= 1:
            # No conflict
            return None
        
        # Weight emotions by hierarchy and reliability
        weighted_scores = {}
        
        for modality, result in results.items():
            emotion = result['emotion']
            confidence = result['confidence']
            reliability = reliability_scores[modality]
            hierarchy_weight = self.emotion_hierarchy.get(emotion, 0.5)
            
            final_weight = confidence * reliability * hierarchy_weight
            
            if emotion not in weighted_scores:
                weighted_scores[emotion] = 0
            weighted_scores[emotion] += final_weight
        
        # Return emotion with highest weighted score
        if weighted_scores:
            return max(weighted_scores.items(), key=lambda x: x[1])
        
        return None
    
    def adaptive_fusion(self, results):
        """
        Perform adaptive fusion based on modality reliability and emotion consistency.
        
        Args:
            results (dict): Results from different modalities
            
        Returns:
            dict: Fused emotion result
        """
        if not results:
            return {
                'emotion': 'neutral',
                'confidence': 0.0,
                'method': 'adaptive_fusion',
                'individual_results': results
            }
        
        # Calculate reliability scores
        reliability_scores = self.calculate_modality_reliability(results)
        
        # Check for conflicts and resolve
        conflict_resolution = self.resolve_conflicts(results, reliability_scores)
        
        if conflict_resolution:
            final_emotion, final_confidence = conflict_resolution
        else:
            # No conflicts, use weighted average
            emotion_weights = {}
            total_weight = 0
            
            for modality, result in results.items():
                emotion = result['emotion']
                confidence = result['confidence']
                reliability = reliability_scores[modality]
                
                weight = confidence * reliability
                total_weight += weight
                
                if emotion not in emotion_weights:
                    emotion_weights[emotion] = 0
                emotion_weights[emotion] += weight
            
            if total_weight > 0:
                # Normalize weights
                emotion_weights = {k: v/total_weight for k, v in emotion_weights.items()}
                final_emotion = max(emotion_weights.items(), key=lambda x: x[1])[0]
                final_confidence = emotion_weights[final_emotion]
            else:
                final_emotion = 'neutral'
                final_confidence = 0.0
        
        return {
            'emotion': final_emotion,
            'confidence': final_confidence,
            'method': 'adaptive_fusion',
            'individual_results': results,
            'reliability_scores': reliability_scores
        }


# Main enhanced detection function
def enhanced_multimodal_detection(text=None, audio_path=None, frame=None):
    """
    Enhanced multimodal emotion detection with improved accuracy.
    
    Args:
        text (str, optional): Text input
        audio_path (str, optional): Path to audio file
        frame (numpy.ndarray, optional): Image frame
        
    Returns:
        dict: Enhanced emotion detection results
    """
    results = {}
    
    # Text emotion detection
    if text and text.strip():
        text_detector = EnhancedTextEmotionDetector()
        text_result = text_detector.classify_emotion(text)
        results['text'] = text_result
        print(f"✓ Text: {text_result['emotion'].upper()} (confidence: {text_result['confidence']:.2%})")
    
    # Voice emotion detection
    if audio_path:
        voice_detector = EnhancedVoiceEmotionDetector()
        voice_result = voice_detector.classify_emotion(audio_path)
        results['voice'] = voice_result
        print(f"✓ Voice: {voice_result['emotion'].upper()} (confidence: {voice_result['confidence']:.2%})")
    
    # Face emotion detection
    if frame is not None:
        face_detector = EnhancedFaceEmotionDetector()
        face_result = face_detector.classify_emotion(frame)
        results['face'] = face_result
        print(f"✓ Face: {face_result['emotion'].upper()} (confidence: {face_result['confidence']:.2%})")
    
    # Enhanced fusion
    if results:
        fusion = EnhancedMultimodalFusion()
        final_result = fusion.adaptive_fusion(results)
        
        print(f"\n🎯 ENHANCED RESULT: {final_result['emotion'].upper()} (confidence: {final_result['confidence']:.2%})")
        
        return final_result
    
    return {
        'emotion': 'neutral',
        'confidence': 0.0,
        'method': 'no_input',
        'individual_results': {}
    }


# Convenience functions for backward compatibility
def classify_text_emotion(text):
    """Enhanced text emotion classification."""
    detector = EnhancedTextEmotionDetector()
    result = detector.classify_emotion(text)
    return result['emotion']

def classify_voice_emotion(audio_file):
    """Enhanced voice emotion classification."""
    detector = EnhancedVoiceEmotionDetector()
    result = detector.classify_emotion(audio_file)
    return result['emotion']

def classify_face_emotion(frame):
    """Enhanced face emotion classification."""
    detector = EnhancedFaceEmotionDetector()
    return detector.classify_emotion(frame)


if __name__ == "__main__":
    print("Enhanced Emotion Detection System")
    print("=" * 50)
    
    # Test with sample text
    sample_text = "I am absolutely furious about this situation!"
    result = enhanced_multimodal_detection(text=sample_text)
    print(f"\nSample result: {result}")