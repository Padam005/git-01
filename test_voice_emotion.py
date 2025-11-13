"""
Test script for voice emotion detection module.
Demonstrates both MFCC-based and CNN-based approaches.
"""

from voice_emotion_detection import VoiceEmotionDetector, record_and_predict_emotion
import os


def test_voice_emotion_detection():
    """Test the voice emotion detection module."""
    
    print("="*70)
    print("Voice Emotion Detection Test")
    print("="*70)
    print()
    print("This demo will test voice emotion detection.")
    print("You can either:")
    print("  1. Record audio from your microphone")
    print("  2. Use an existing .wav file")
    print()
    
    # Initialize detector
    detector = VoiceEmotionDetector(model_type='mfcc_based')
    
    # Option selection
    choice = input("Choose option (1 or 2): ").strip()
    
    if choice == '1':
        # Record audio
        print("\n" + "-"*70)
        print("Recording Audio")
        print("-"*70)
        
        duration = input("Enter recording duration in seconds (default 5): ").strip()
        duration = int(duration) if duration else 5
        
        print(f"\nPrepare to speak for {duration} seconds.")
        print("Try expressing different emotions:")
        print("  - Happy: Speak with excitement and joy")
        print("  - Sad: Speak with low energy and sadness")
        print("  - Angry: Speak with intensity and frustration")
        print("  - Neutral: Speak calmly and normally")
        print()
        
        input("Press Enter when ready to start recording...")
        
        # Record
        audio_file = detector.record_audio(duration=duration)
        
        # Predict emotion
        print("\n" + "-"*70)
        print("Analyzing emotion...")
        print("-"*70)
        emotion = detector.classify_audio_emotion(audio_file)
        
        print("\n" + "="*70)
        print(f"RESULT: Detected Emotion = {emotion.upper()}")
        print("="*70)
    
    elif choice == '2':
        # Load from file
        print("\n" + "-"*70)
        print("Loading Audio File")
        print("-"*70)
        
        file_path = input("Enter path to .wav file: ").strip()
        
        if not os.path.exists(file_path):
            print(f"Error: File not found - {file_path}")
            return
        
        # Predict emotion
        print("\n" + "-"*70)
        print("Analyzing emotion...")
        print("-"*70)
        emotion = detector.classify_audio_emotion(file_path)
        
        print("\n" + "="*70)
        print(f"RESULT: Detected Emotion = {emotion.upper()}")
        print("="*70)
    
    else:
        print("Invalid option selected.")
        return
    
    # Additional information
    print("\nNote: This is a basic implementation using MFCC features.")
    print("For better accuracy, consider:")
    print("  - Training a model on emotion datasets (RAVDESS, TESS, etc.)")
    print("  - Using pretrained models from HuggingFace")
    print("  - Implementing deep learning models (CNN, RNN, etc.)")


def demo_multiple_recordings():
    """Demo with multiple recordings to compare emotions."""
    
    print("="*70)
    print("Multiple Recordings Emotion Comparison")
    print("="*70)
    print()
    print("Record multiple voice samples with different emotions")
    print("and compare the results.")
    print()
    
    detector = VoiceEmotionDetector(model_type='mfcc_based')
    
    num_recordings = int(input("How many recordings do you want to make? (1-5): ") or "3")
    duration = int(input("Duration for each recording (seconds, default 3): ") or "3")
    
    results = []
    
    for i in range(num_recordings):
        print(f"\n{'='*70}")
        print(f"Recording {i+1} of {num_recordings}")
        print("="*70)
        
        emotion_to_express = input(f"What emotion will you express? (or press Enter): ").strip()
        if emotion_to_express:
            print(f"Express: {emotion_to_express}")
        
        input("Press Enter to start recording...")
        
        # Record
        audio_file = f"recording_{i+1}.wav"
        detector.record_audio(duration=duration, output_file=audio_file)
        
        # Predict
        emotion = detector.classify_audio_emotion(audio_file)
        
        results.append({
            'recording': i+1,
            'intended': emotion_to_express or 'N/A',
            'detected': emotion,
            'file': audio_file
        })
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY OF ALL RECORDINGS")
    print("="*70)
    print(f"{'#':<5} {'Intended':<15} {'Detected':<15} {'File':<20}")
    print("-"*70)
    
    for result in results:
        print(f"{result['recording']:<5} {result['intended']:<15} "
              f"{result['detected']:<15} {result['file']:<20}")
    
    print("="*70)


if __name__ == "__main__":
    print("\nSelect a test mode:")
    print("1. Single voice emotion detection")
    print("2. Multiple recordings comparison")
    print()
    
    mode = input("Enter choice (1 or 2): ").strip()
    
    if mode == '1':
        test_voice_emotion_detection()
    elif mode == '2':
        demo_multiple_recordings()
    else:
        print("Invalid choice. Running single detection mode...")
        test_voice_emotion_detection()
