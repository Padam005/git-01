"""
Simple test script for multimodal emotion detection.
Demonstrates combining text, voice, and facial emotion with different fusion methods.
"""

from multimodal_emotion import multimodal_emotion_detection
import numpy as np


def test_multimodal_text_only():
    """Test with text input only."""
    print("\n" + "="*70)
    print("TEST 1: Text-Only Emotion Detection")
    print("="*70)
    
    text = "I am extremely happy and excited about this!"
    
    result = multimodal_emotion_detection(
        text=text,
        fusion_method='weighted_voting'
    )
    
    print(f"\nInput: '{text}'")
    print(f"Result: {result['final_emotion'].upper()}")
    print(f"Confidence: {result['confidence']:.2%}")


def test_multimodal_text_and_voice():
    """Test with text and voice inputs."""
    print("\n" + "="*70)
    print("TEST 2: Text + Voice Emotion Detection")
    print("="*70)
    
    text = "I'm feeling wonderful today!"
    audio_path = input("Enter path to audio file (or press Enter to skip): ").strip()
    
    if not audio_path:
        print("Skipping - no audio provided")
        return
    
    result = multimodal_emotion_detection(
        text=text,
        audio_path=audio_path,
        fusion_method='weighted_voting'
    )
    
    print(f"\nText: '{text}'")
    print(f"Audio: {audio_path}")
    print(f"\nCombined Result: {result['final_emotion'].upper()}")
    print(f"Confidence: {result['confidence']:.2%}")


def test_all_fusion_methods():
    """Test all fusion methods with same inputs."""
    print("\n" + "="*70)
    print("TEST 3: Comparing Fusion Methods")
    print("="*70)
    
    # Simulated scenario: text says happy, let's see what happens
    text = "I am so happy and joyful!"
    
    fusion_methods = ['majority_voting', 'weighted_voting', 'average_confidence']
    
    print(f"\nInput Text: '{text}'")
    print("\nTesting different fusion methods:\n")
    
    for method in fusion_methods:
        print(f"\n{'='*70}")
        print(f"Method: {method.replace('_', ' ').title()}")
        print('='*70)
        
        result = multimodal_emotion_detection(
            text=text,
            fusion_method=method
        )
        
        print(f"\n✓ Result: {result['final_emotion'].upper()} "
              f"(confidence: {result['confidence']:.2%})")


def simulate_multimodal_scenario():
    """
    Simulate a multimodal scenario with hypothetical results.
    This is useful for understanding how fusion works without actual inputs.
    """
    print("\n" + "="*70)
    print("TEST 4: Simulated Multimodal Scenario")
    print("="*70)
    print("\nScenario: Person says 'I'm fine' (neutral text) but voice and")
    print("          facial expression show sadness")
    print()
    
    # We'll simulate by providing text and explaining the concept
    text = "I'm fine, everything is okay"
    
    print(f"Text Input: '{text}'")
    print("Voice Input: (imagine sad, low-energy voice)")
    print("Facial Input: (imagine sad facial expression)")
    print()
    print("Expected behavior:")
    print("  - Text emotion: likely 'neutral'")
    print("  - Voice emotion: likely 'sad' (from tone/pitch)")
    print("  - Face emotion: likely 'sad' (from expression)")
    print()
    print("Multimodal fusion would detect INCONSISTENCY and likely predict")
    print("'sad' with moderate confidence (2 out of 3 modalities agree)")
    print()
    print("This demonstrates how multimodal detection can catch cases where")
    print("verbal content doesn't match non-verbal cues!")
    
    # Run with just text to show
    result = multimodal_emotion_detection(
        text=text,
        fusion_method='weighted_voting'
    )


if __name__ == "__main__":
    print("\n" + "="*70)
    print("MULTIMODAL EMOTION DETECTION - TEST SUITE")
    print("="*70)
    print("\nSelect test:")
    print("1. Text-only detection")
    print("2. Text + Voice detection")
    print("3. Compare all fusion methods")
    print("4. Simulated multimodal scenario (educational)")
    print("5. Run all tests")
    
    choice = input("\nEnter choice (1-5): ").strip()
    
    if choice == '1':
        test_multimodal_text_only()
    elif choice == '2':
        test_multimodal_text_and_voice()
    elif choice == '3':
        test_all_fusion_methods()
    elif choice == '4':
        simulate_multimodal_scenario()
    elif choice == '5':
        test_multimodal_text_only()
        test_all_fusion_methods()
        simulate_multimodal_scenario()
    else:
        print("Invalid choice")
    
    print("\n" + "="*70)
    print("✓ Test complete!")
    print("="*70 + "\n")
