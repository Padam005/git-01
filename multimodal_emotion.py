"""
Multimodal Emotion Detection Module
Combines text, voice, and facial emotion detection for robust emotion recognition.
"""

import cv2
import numpy as np
from collections import Counter
from deepface import DeepFace

# Import emotion detection functions
from emotion_detection import classify_text_emotion, classify_voice_emotion


def classify_face_emotion(frame):
    """
    Classify emotion from a video frame using DeepFace.
    
    Args:
        frame: OpenCV image/frame (numpy array)
        
    Returns:
        dict: Contains 'emotion' (str) and 'confidence' (float)
    """
    try:
        # Analyze the frame
        results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        
        if results and len(results) > 0:
            dominant_emotion = results[0]['dominant_emotion']
            # Get confidence for the dominant emotion
            all_emotions = results[0]['emotion']
            confidence = all_emotions.get(dominant_emotion, 0) / 100.0  # Convert percentage to 0-1
            
            return {
                'emotion': dominant_emotion.lower(),
                'confidence': confidence,
                'all_emotions': {k.lower(): v/100.0 for k, v in all_emotions.items()}
            }
    except Exception as e:
        print(f"Error in face emotion detection: {e}")
    
    return {'emotion': 'neutral', 'confidence': 0.0, 'all_emotions': {}}


def multimodal_emotion_detection(text=None, audio_path=None, frame=None, 
                                 fusion_method='weighted_voting'):
    """
    Combine emotion predictions from multiple modalities.
    
    Args:
        text (str, optional): Text input for emotion analysis
        audio_path (str, optional): Path to audio file (.wav)
        frame (numpy.ndarray, optional): Video frame for facial emotion detection
        fusion_method (str): Method to combine results
            - 'majority_voting': Simple majority vote
            - 'weighted_voting': Vote weighted by confidence scores
            - 'average_confidence': Average confidence across modalities
    
    Returns:
        dict: {
            'final_emotion': str,
            'confidence': float,
            'individual_results': dict,
            'method': str
        }
    """
    
    results = {}
    emotions_list = []
    confidences = {}
    
    print("\n" + "="*70)
    print("MULTIMODAL EMOTION DETECTION")
    print("="*70)
    
    # 1. Text Emotion Detection
    if text is not None and text.strip():
        print("\n[1/3] Analyzing text emotion...")
        try:
            # Get text emotion with confidence
            from transformers import pipeline
            text_classifier = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                return_all_scores=False
            )
            text_result = text_classifier(text)[0]
            emotion = text_result['label'].lower()
            confidence = text_result['score']
            
            results['text'] = {
                'emotion': emotion,
                'confidence': confidence
            }
            emotions_list.append(emotion)
            confidences['text'] = confidence
            
            print(f"  ✓ Text: {emotion.upper()} (confidence: {confidence:.2%})")
        except Exception as e:
            print(f"  ✗ Text analysis failed: {e}")
    
    # 2. Voice Emotion Detection
    if audio_path is not None:
        print("\n[2/3] Analyzing voice emotion...")
        try:
            emotion = classify_voice_emotion(audio_path)
            
            # Voice emotion detector returns just the label, assign moderate confidence
            results['voice'] = {
                'emotion': emotion,
                'confidence': 0.75  # Default confidence for MFCC-based detection
            }
            emotions_list.append(emotion)
            confidences['voice'] = 0.75
            
            print(f"  ✓ Voice: {emotion.upper()} (confidence: 75%)")
        except Exception as e:
            print(f"  ✗ Voice analysis failed: {e}")
    
    # 3. Facial Emotion Detection
    if frame is not None:
        print("\n[3/3] Analyzing facial emotion...")
        try:
            face_result = classify_face_emotion(frame)
            emotion = face_result['emotion']
            confidence = face_result['confidence']
            
            results['face'] = {
                'emotion': emotion,
                'confidence': confidence
            }
            emotions_list.append(emotion)
            confidences['face'] = confidence
            
            print(f"  ✓ Face: {emotion.upper()} (confidence: {confidence:.2%})")
        except Exception as e:
            print(f"  ✗ Face analysis failed: {e}")
    
    # Fusion of results
    print("\n" + "-"*70)
    print("FUSION PROCESS")
    print("-"*70)
    
    if not emotions_list:
        return {
            'final_emotion': 'unknown',
            'confidence': 0.0,
            'individual_results': results,
            'method': fusion_method,
            'message': 'No valid emotion predictions from any modality'
        }
    
    final_emotion = None
    final_confidence = 0.0
    
    if fusion_method == 'majority_voting':
        # Simple majority vote
        emotion_counts = Counter(emotions_list)
        final_emotion = emotion_counts.most_common(1)[0][0]
        # Confidence is proportion of votes
        final_confidence = emotion_counts[final_emotion] / len(emotions_list)
        
        print(f"\nMethod: Majority Voting")
        print(f"Vote counts: {dict(emotion_counts)}")
    
    elif fusion_method == 'weighted_voting':
        # Vote weighted by confidence scores
        emotion_weights = {}
        
        for modality, result in results.items():
            emotion = result['emotion']
            confidence = result['confidence']
            
            if emotion not in emotion_weights:
                emotion_weights[emotion] = 0.0
            emotion_weights[emotion] += confidence
        
        # Get emotion with highest weighted score
        final_emotion = max(emotion_weights.items(), key=lambda x: x[1])[0]
        # Normalize confidence
        total_weight = sum(emotion_weights.values())
        final_confidence = emotion_weights[final_emotion] / total_weight if total_weight > 0 else 0.0
        
        print(f"\nMethod: Weighted Voting")
        print(f"Weighted scores: {emotion_weights}")
    
    elif fusion_method == 'average_confidence':
        # For each unique emotion, average its confidences
        emotion_confidences = {}
        
        for modality, result in results.items():
            emotion = result['emotion']
            confidence = result['confidence']
            
            if emotion not in emotion_confidences:
                emotion_confidences[emotion] = []
            emotion_confidences[emotion].append(confidence)
        
        # Average confidences and pick highest
        emotion_avg = {e: np.mean(confs) for e, confs in emotion_confidences.items()}
        final_emotion = max(emotion_avg.items(), key=lambda x: x[1])[0]
        final_confidence = emotion_avg[final_emotion]
        
        print(f"\nMethod: Average Confidence")
        print(f"Average confidences: {emotion_avg}")
    
    print(f"\n{'='*70}")
    print(f"FINAL RESULT: {final_emotion.upper()} (confidence: {final_confidence:.2%})")
    print(f"{'='*70}")
    
    return {
        'final_emotion': final_emotion,
        'confidence': final_confidence,
        'individual_results': results,
        'method': fusion_method,
        'num_modalities': len(results)
    }


def demonstrate_multimodal():
    """
    Interactive demonstration of multimodal emotion detection.
    """
    print("\n" + "="*70)
    print("MULTIMODAL EMOTION DETECTION DEMO")
    print("="*70)
    print("\nThis function combines multiple emotion detection methods:")
    print("  • Text analysis (BERT)")
    print("  • Voice analysis (MFCC features)")
    print("  • Facial expression analysis (DeepFace)")
    print()
    
    # Get inputs
    text_input = input("Enter text to analyze (or press Enter to skip): ").strip() or None
    
    audio_input = input("Enter path to audio file (or press Enter to skip): ").strip() or None
    
    use_webcam = input("Use webcam for facial detection? (yes/no): ").strip().lower()
    frame_input = None
    
    if use_webcam == 'yes':
        print("\nOpening webcam... Press SPACE to capture, ESC to skip")
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to access webcam")
                break
            
            cv2.putText(frame, "Press SPACE to capture, ESC to skip", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Capture Face", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE key
                frame_input = frame.copy()
                print("✓ Frame captured!")
                break
            elif key == 27:  # ESC key
                print("Skipped facial capture")
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    # Choose fusion method
    print("\nSelect fusion method:")
    print("  1. Majority Voting (simple vote)")
    print("  2. Weighted Voting (confidence-based)")
    print("  3. Average Confidence")
    
    method_choice = input("Enter choice (1/2/3, default=2): ").strip() or "2"
    
    method_map = {
        '1': 'majority_voting',
        '2': 'weighted_voting',
        '3': 'average_confidence'
    }
    fusion_method = method_map.get(method_choice, 'weighted_voting')
    
    # Run multimodal detection
    result = multimodal_emotion_detection(
        text=text_input,
        audio_path=audio_input,
        frame=frame_input,
        fusion_method=fusion_method
    )
    
    # Display detailed results
    print("\n" + "="*70)
    print("DETAILED RESULTS")
    print("="*70)
    
    if result['individual_results']:
        print("\nIndividual Modality Results:")
        for modality, data in result['individual_results'].items():
            print(f"  {modality.capitalize():<10}: {data['emotion'].upper():<12} "
                  f"(confidence: {data['confidence']:.2%})")
    
    print(f"\nFusion Method: {result['method'].replace('_', ' ').title()}")
    print(f"Modalities Used: {result['num_modalities']}")
    print(f"\n🎯 FINAL EMOTION: {result['final_emotion'].upper()}")
    print(f"   Confidence: {result['confidence']:.2%}")
    print("="*70)


if __name__ == "__main__":
    demonstrate_multimodal()
