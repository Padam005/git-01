"""
Multi-Modal Emotion Detection Demo
Demonstrates facial, text, and voice emotion detection together.
"""

from emotion_detection import classify_text_emotion, classify_voice_emotion, record_and_classify_voice
from multimodal_emotion import multimodal_emotion_detection
import cv2
import os


def demo_all_emotion_detection():
    """
    Demonstrate all three emotion detection methods.
    """
    print("="*70)
    print("MULTI-MODAL EMOTION DETECTION SYSTEM")
    print("="*70)
    print("\nThis system can detect emotions from:")
    print("  1. Text (using BERT)")
    print("  2. Voice/Audio (using MFCC features)")
    print("  3. Facial expressions (using DeepFace - run emotion_detection.py)")
    print()
    
    results = {}
    
    # 1. Text Emotion Detection
    print("\n" + "="*70)
    print("1. TEXT EMOTION DETECTION")
    print("="*70)
    
    text_input = input("\nEnter a sentence to analyze (or press Enter to skip): ").strip()
    
    if text_input:
        emotion = classify_text_emotion(text_input)
        results['text'] = emotion
        print(f"\n✓ Text Emotion: {emotion.upper()}")
    else:
        print("Skipped text analysis.")
    
    # 2. Voice Emotion Detection
    print("\n" + "="*70)
    print("2. VOICE EMOTION DETECTION")
    print("="*70)
    
    voice_choice = input("\nDo you want to analyze voice emotion? (yes/no): ").strip().lower()
    
    if voice_choice == 'yes':
        record_choice = input("Record new audio or use existing file? (record/file/skip): ").strip().lower()
        
        if record_choice == 'record':
            duration = int(input("Recording duration in seconds (default 5): ") or "5")
            print("\nPrepare to speak with emotion...")
            input("Press Enter when ready to start recording...")
            
            emotion = record_and_classify_voice(duration=duration)
            results['voice'] = emotion
            print(f"\n✓ Voice Emotion: {emotion.upper()}")
        
        elif record_choice == 'file':
            file_path = input("Enter path to .wav file: ").strip()
            if os.path.exists(file_path):
                emotion = classify_voice_emotion(file_path)
                results['voice'] = emotion
                print(f"\n✓ Voice Emotion: {emotion.upper()}")
            else:
                print(f"File not found: {file_path}")
        else:
            print("Skipped voice analysis.")
    else:
        print("Skipped voice analysis.")
    
    # Summary
    print("\n" + "="*70)
    print("EMOTION DETECTION SUMMARY")
    print("="*70)
    
    if results:
        for modality, emotion in results.items():
            print(f"  {modality.capitalize():<15}: {emotion.upper()}")
        
        # Check if emotions are consistent
        unique_emotions = set(results.values())
        if len(unique_emotions) == 1:
            print(f"\n✓ Consistent emotion detected: {list(unique_emotions)[0].upper()}")
        else:
            print(f"\n⚠ Mixed emotions detected: {', '.join([e.upper() for e in unique_emotions])}")
    else:
        print("  No analysis performed.")
    
    print("="*70)
    
    # Note about facial detection
    print("\nNote: To add facial emotion detection, run:")
    print("  python emotion_detection.py")
    print("This will open your webcam for real-time facial emotion analysis.")


def quick_test_all_methods():
    """Quick test of all methods with predefined inputs."""
    
    print("="*70)
    print("QUICK TEST - All Emotion Detection Methods")
    print("="*70)
    
    # Test text emotion
    print("\n1. Testing Text Emotion Detection")
    print("-"*70)
    test_texts = [
        "I am so happy and excited!",
        "This is terrible and makes me angry.",
        "I feel sad and depressed."
    ]
    
    for text in test_texts:
        emotion = classify_text_emotion(text)
    
    # Test voice emotion
    print("\n2. Testing Voice Emotion Detection")
    print("-"*70)
    choice = input("Record a voice sample? (yes/no): ").strip().lower()
    
    if choice == 'yes':
        print("\nExpress happiness in your voice...")
        input("Press Enter to record for 3 seconds...")
        emotion = record_and_classify_voice(duration=3)
        print(f"Detected: {emotion}")
    
    print("\n" + "="*70)


def demo_multimodal_fusion():
    """
    Demonstrate the multimodal fusion function that combines all three methods.
    """
    print("="*70)
    print("MULTIMODAL FUSION - COMBINED EMOTION DETECTION")
    print("="*70)
    print("\nThis demo combines text, voice, and facial emotion detection")
    print("using advanced fusion techniques (weighted voting).\n")
    
    # Get text input
    text_input = input("Enter text to analyze (or press Enter to skip): ").strip()
    text_input = text_input if text_input else None
    
    # Get audio input
    audio_path = None
    audio_choice = input("\nInclude voice analysis? (yes/no): ").strip().lower()
    
    if audio_choice == 'yes':
        record_or_file = input("Record audio or use file? (record/file): ").strip().lower()
        
        if record_or_file == 'record':
            duration = int(input("Recording duration in seconds (default 5): ") or "5")
            print("\nPrepare to speak with emotion...")
            input("Press Enter when ready to start recording...")
            
            # Record audio
            from voice_emotion_detection import VoiceEmotionDetector
            detector = VoiceEmotionDetector()
            audio_path = detector.record_audio(duration=duration)
            print(f"✓ Audio saved to: {audio_path}")
        
        elif record_or_file == 'file':
            audio_path = input("Enter path to .wav file: ").strip()
            if not os.path.exists(audio_path):
                print(f"File not found: {audio_path}")
                audio_path = None
    
    # Get facial input
    frame = None
    face_choice = input("\nInclude facial analysis? (yes/no): ").strip().lower()
    
    if face_choice == 'yes':
        print("\nOpening webcam... Press SPACE to capture your expression, ESC to skip")
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame_temp = cap.read()
            if not ret:
                print("Failed to access webcam")
                break
            
            # Display instructions
            cv2.putText(frame_temp, "Press SPACE to capture, ESC to skip", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Capture Facial Expression", frame_temp)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE key
                frame = frame_temp.copy()
                print("✓ Frame captured!")
                break
            elif key == 27:  # ESC key
                print("Skipped facial capture")
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    # Choose fusion method
    print("\n" + "="*70)
    print("Select fusion method:")
    print("  1. Majority Voting - Simple vote count")
    print("  2. Weighted Voting - Weighted by confidence (RECOMMENDED)")
    print("  3. Average Confidence - Average scores per emotion")
    
    method_choice = input("\nEnter choice (1/2/3, default=2): ").strip() or "2"
    
    method_map = {
        '1': 'majority_voting',
        '2': 'weighted_voting',
        '3': 'average_confidence'
    }
    fusion_method = method_map.get(method_choice, 'weighted_voting')
    
    # Run multimodal detection
    result = multimodal_emotion_detection(
        text=text_input,
        audio_path=audio_path,
        frame=frame,
        fusion_method=fusion_method
    )
    
    # Display detailed summary
    print("\n" + "="*70)
    print("COMPREHENSIVE ANALYSIS SUMMARY")
    print("="*70)
    
    if result['individual_results']:
        print("\n📊 Individual Modality Results:")
        print("-"*70)
        for modality, data in result['individual_results'].items():
            print(f"  {modality.capitalize():<10}: {data['emotion'].upper():<15} "
                  f"Confidence: {data['confidence']:.1%}")
        
        print("\n🔄 Fusion Details:")
        print("-"*70)
        print(f"  Method Used: {result['method'].replace('_', ' ').title()}")
        print(f"  Modalities Combined: {result['num_modalities']}")
        
        print("\n🎯 FINAL RESULT:")
        print("-"*70)
        print(f"  Emotion: {result['final_emotion'].upper()}")
        print(f"  Overall Confidence: {result['confidence']:.1%}")
        
        # Provide interpretation
        if result['confidence'] >= 0.8:
            interpretation = "STRONG - High agreement across modalities"
        elif result['confidence'] >= 0.6:
            interpretation = "MODERATE - Good consensus"
        else:
            interpretation = "WEAK - Mixed signals from different modalities"
        
        print(f"  Interpretation: {interpretation}")
    else:
        print("\n⚠ No valid predictions from any modality")
    
    print("="*70)
    
    return result


if __name__ == "__main__":
    print("\nSelect mode:")
    print("1. Full interactive demo (individual methods)")
    print("2. Quick test")
    print("3. Multimodal Fusion Demo (RECOMMENDED)")
    
    mode = input("\nEnter choice (1/2/3): ").strip()
    
    if mode == '2':
        quick_test_all_methods()
    elif mode == '3':
        demo_multimodal_fusion()
    else:
        demo_all_emotion_detection()
    
    print("\n✓ Demo complete!\n")
