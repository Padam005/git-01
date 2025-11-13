"""
Test script for the enhanced emotion detection system
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_enhanced_text_detection():
    """Test enhanced text emotion detection."""
    print("=" * 60)
    print("TESTING ENHANCED TEXT EMOTION DETECTION")
    print("=" * 60)
    
    try:
        from enhanced_emotion_detection import EnhancedTextEmotionDetector
        
        detector = EnhancedTextEmotionDetector()
        
        test_texts = [
            "I am absolutely thrilled and excited about this amazing opportunity!",
            "This situation makes me incredibly angry and frustrated.",
            "I feel so sad and depressed about what happened.",
            "I'm terrified and scared about the future.",
            "What a wonderful surprise! I can't believe it!",
            "This is disgusting and revolting.",
            "Today is just a normal day, nothing special."
        ]
        
        for text in test_texts:
            result = detector.classify_emotion(text)
            print(f"\nText: '{text[:50]}...'")
            print(f"Emotion: {result['emotion'].upper()}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"All scores: {result['all_scores']}")
            print("-" * 40)
        
        return True
        
    except Exception as e:
        print(f"Error in text detection test: {e}")
        return False

def test_enhanced_face_detection():
    """Test enhanced face emotion detection."""
    print("\n" + "=" * 60)
    print("TESTING ENHANCED FACE EMOTION DETECTION")
    print("=" * 60)
    
    try:
        import cv2
        import numpy as np
        from enhanced_emotion_detection import EnhancedFaceEmotionDetector
        
        detector = EnhancedFaceEmotionDetector()
        
        # Create a dummy image (in real use, this would be a webcam frame or uploaded image)
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        print("Testing with dummy frame (no real face)...")
        result = detector.classify_emotion(dummy_frame)
        
        print(f"Emotion: {result['emotion'].upper()}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Face detected: {result['face_detected']}")
        print(f"All emotions: {result['all_emotions']}")
        
        return True
        
    except Exception as e:
        print(f"Error in face detection test: {e}")
        return False

def test_enhanced_multimodal_fusion():
    """Test enhanced multimodal fusion."""
    print("\n" + "=" * 60)
    print("TESTING ENHANCED MULTIMODAL FUSION")
    print("=" * 60)
    
    try:
        from enhanced_emotion_detection import EnhancedMultimodalFusion
        
        fusion = EnhancedMultimodalFusion()
        
        # Simulate results from different modalities
        mock_results = {
            'text': {
                'emotion': 'happy',
                'confidence': 0.85
            },
            'voice': {
                'emotion': 'happy',
                'confidence': 0.72
            },
            'face': {
                'emotion': 'neutral',
                'confidence': 0.65,
                'face_detected': True
            }
        }
        
        print("Mock input results:")
        for modality, result in mock_results.items():
            print(f"  {modality}: {result['emotion']} ({result['confidence']:.2%})")
        
        # Test fusion
        fused_result = fusion.adaptive_fusion(mock_results)
        
        print(f"\nFused Result:")
        print(f"Final Emotion: {fused_result['emotion'].upper()}")
        print(f"Confidence: {fused_result['confidence']:.2%}")
        print(f"Method: {fused_result['method']}")
        print(f"Reliability scores: {fused_result.get('reliability_scores', {})}")
        
        return True
        
    except Exception as e:
        print(f"Error in multimodal fusion test: {e}")
        return False

def test_enhanced_system():
    """Test the complete enhanced system."""
    print("\n" + "=" * 60)
    print("TESTING COMPLETE ENHANCED SYSTEM")
    print("=" * 60)
    
    try:
        from enhanced_emotion_detection import enhanced_multimodal_detection
        
        # Test with text only
        print("\nTesting with text input only:")
        result = enhanced_multimodal_detection(
            text="I am absolutely furious about this terrible situation!"
        )
        
        print(f"Result: {result['emotion'].upper()} ({result['confidence']:.2%})")
        print(f"Individual results: {result['individual_results']}")
        
        return True
        
    except Exception as e:
        print(f"Error in complete system test: {e}")
        return False

def main():
    """Run all tests."""
    print("ENHANCED EMOTION DETECTION SYSTEM - TEST SUITE")
    print("=" * 80)
    
    tests = [
        ("Enhanced Text Detection", test_enhanced_text_detection),
        ("Enhanced Face Detection", test_enhanced_face_detection),
        ("Enhanced Multimodal Fusion", test_enhanced_multimodal_fusion),
        ("Complete Enhanced System", test_enhanced_system)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\nRunning {test_name}...")
        try:
            success = test_func()
            results.append((test_name, success))
            if success:
                print(f"PASSED: {test_name}")
            else:
                print(f"FAILED: {test_name}")
        except Exception as e:
            print(f"ERROR: {test_name} - {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "PASSED" if success else "FAILED"
        print(f"{test_name:<30} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("All tests passed! Enhanced system is ready to use.")
        print("\nTo run the enhanced Streamlit app:")
        print("streamlit run enhanced_streamlit_app.py")
    else:
        print("Some tests failed. Please check the error messages above.")

if __name__ == "__main__":
    main()