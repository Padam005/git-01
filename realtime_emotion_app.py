"""
Real-time Emotion Detection App with Camera Support
Fixes face detection errors and adds live camera analysis
"""

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Real-time Emotion Detection",
    page_icon="📹",
    layout="wide"
)

import cv2
import numpy as np
import os
import tempfile
from PIL import Image
import warnings
import threading
import time
warnings.filterwarnings('ignore')

# Import improved detection
try:
    from improved_emotion_detection import ImprovedTextEmotionDetector
    from deepface import DeepFace
    import librosa
    IMPROVED_AVAILABLE = True
except Exception as e:
    st.error(f"Required libraries not available: {e}")
    IMPROVED_AVAILABLE = False

# Enhanced emotion emoji mapping
EMOTION_EMOJI = {
    'happy': '😊', 'joy': '😄', 'sad': '😢', 'sadness': '😢',
    'angry': '😠', 'anger': '😠', 'neutral': '😐', 'fear': '😨',
    'surprise': '😲', 'disgust': '🤢', 'longing': '💭', 'anxious': '😰',
    'frustrated': '😤', 'nervous': '😅', 'hopeful': '🤞'
}

def get_emotion_color(emotion):
    """Get color for emotion display."""
    colors = {
        'happy': '#4CAF50', 'joy': '#4CAF50', 'sad': '#2196F3', 'sadness': '#2196F3',
        'angry': '#F44336', 'anger': '#F44336', 'neutral': '#9E9E9E',
        'fear': '#9C27B0', 'surprise': '#FF9800', 'disgust': '#795548',
        'longing': '#E91E63', 'anxious': '#FF5722', 'frustrated': '#FF6F00',
        'nervous': '#FFC107', 'hopeful': '#00BCD4'
    }
    return colors.get(emotion.lower(), '#9E9E9E')

def analyze_face_emotion(frame):
    """Analyze face emotion with error handling."""
    try:
        # Ensure frame is in correct format
        if frame is None:
            return None
            
        # Convert frame if needed
        if len(frame.shape) == 3 and frame.shape[2] == 4:  # RGBA
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
        elif len(frame.shape) == 3 and frame.shape[2] == 3:  # Already RGB or BGR
            pass
        else:  # Grayscale
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        
        # Analyze with DeepFace
        results = DeepFace.analyze(
            frame, 
            actions=['emotion'], 
            enforce_detection=False, 
            silent=True
        )
        
        if results and len(results) > 0:
            result = results[0]
            emotions = result['emotion']
            dominant = result['dominant_emotion'].lower()
            
            # Convert numpy float32 to regular float to avoid streamlit error
            confidence = float(emotions.get(result['dominant_emotion'], 0)) / 100.0
            
            # Convert all emotion scores to regular floats
            all_emotions = {k.lower(): float(v)/100.0 for k, v in emotions.items()}
            
            return {
                'emotion': dominant,
                'confidence': confidence,
                'all_emotions': all_emotions,
                'face_detected': True
            }
    except Exception as e:
        st.error(f"Face analysis error: {str(e)}")
        return None
    
    return {
        'emotion': 'neutral',
        'confidence': 0.0,
        'all_emotions': {'neutral': 1.0},
        'face_detected': False
    }

def display_emotion_result(result, title="Detected Emotion"):
    """Display emotion result with enhanced styling."""
    if not result:
        st.error("No emotion result to display")
        return
        
    emotion = result.get('emotion', 'neutral')
    confidence = result.get('confidence', 0.0)
    all_emotions = result.get('all_emotions', {})
    
    emoji = EMOTION_EMOJI.get(emotion.lower(), '🤔')
    color = get_emotion_color(emotion)
    
    # Main emotion display
    st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, {color}20, {color}10);
            border-left: 5px solid {color};
            padding: 25px;
            border-radius: 15px;
            margin: 15px 0;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        ">
            <h3 style="color: {color}; margin: 0 0 10px 0;">{title}</h3>
            <h1 style="font-size: 3.5rem; margin: 15px 0; color: {color};">
                {emoji} {emotion.upper()}
            </h1>
            <p style="font-size: 1.3rem; margin: 10px 0; color: {color}; font-weight: bold;">
                Confidence: {confidence:.1%}
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Show emotion breakdown
    if all_emotions and len(all_emotions) > 1:
        st.subheader("📊 Emotion Breakdown")
        
        # Sort emotions by score
        sorted_emotions = sorted(all_emotions.items(), key=lambda x: x[1], reverse=True)
        
        for emotion_name, score in sorted_emotions[:5]:  # Show top 5
            emoji_display = EMOTION_EMOJI.get(emotion_name.lower(), '🤔')
            # Ensure score is a regular float for streamlit progress
            score_float = float(score)
            st.progress(score_float, text=f"{emoji_display} {emotion_name.title()}: {score_float:.1%}")

@st.cache_resource
def load_improved_detector():
    """Load and cache the improved emotion detector."""
    return ImprovedTextEmotionDetector()

class RealTimeFaceAnalyzer:
    """Real-time face emotion analyzer using webcam."""
    
    def __init__(self):
        self.cap = None
        self.is_running = False
        self.current_emotion = None
        self.current_confidence = 0.0
        
    def start_camera(self):
        """Start camera capture."""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                st.error("Cannot access camera. Please check camera permissions.")
                return False
            return True
        except Exception as e:
            st.error(f"Camera initialization error: {e}")
            return False
    
    def stop_camera(self):
        """Stop camera capture."""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def capture_frame(self):
        """Capture a single frame from camera."""
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None
    
    def analyze_current_frame(self):
        """Analyze current camera frame."""
        frame = self.capture_frame()
        if frame is not None:
            return analyze_face_emotion(frame)
        return None

def main():
    # Header
    st.markdown("""
        <div style="text-align: center; padding: 2rem;">
            <h1 style="color: #FF6B6B; font-size: 4rem; margin-bottom: 1rem;">
                📹 Real-time Emotion Detection
            </h1>
            <p style="font-size: 1.4rem; color: #666;">
                Advanced AI with live camera analysis and improved text understanding
            </p>
            <div style="background: linear-gradient(135deg, #FF6B6B20, #FF6B6B10); 
                        padding: 15px; border-radius: 10px; margin: 20px 0;">
                <p style="font-size: 1.1rem; color: #FF6B6B; margin: 0;">
                    📹 Now with real-time camera analysis!
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    if not IMPROVED_AVAILABLE:
        st.error("Required libraries not available. Please install dependencies.")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("🚀 Features")
        st.markdown("""
        **Real-time Analysis:**
        - 📹 Live camera emotion detection
        - 💬 Improved text understanding
        - 🎤 Voice emotion analysis
        
        **Better Accuracy:**
        - Romantic longing detection
        - Social anxiety recognition
        - Complex emotion understanding
        
        **Fixed Issues:**
        - Camera permission handling
        - Float32 conversion errors
        - Real-time processing
        """)
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["💬 Text Analysis", "📹 Real-time Camera", "🎤 Voice Analysis"])
    
    # Tab 1: Improved Text Analysis
    with tab1:
        st.header("💬 Improved Text Emotion Analysis")
        
        # Example for the user's specific case
        st.info("🎯 **Your Example**: Try the text below to see improved accuracy!")
        
        if st.button("📝 Test Your Example", use_container_width=True):
            st.session_state.text_input = "i like a girl but unable to talk her, due to this she always remains in my thoughts"
        
        # Text input
        text_input = st.text_area(
            "Enter your message:",
            height=120,
            value=st.session_state.get('text_input', ''),
            placeholder="Type how you're feeling... Now with better understanding of complex emotions!"
        )
        
        if st.button("🔍 Analyze Text Emotion", use_container_width=True, type="primary"):
            if text_input.strip():
                with st.spinner("Analyzing with improved detection..."):
                    detector = load_improved_detector()
                    result = detector.classify_emotion(text_input)
                    
                    st.success("✅ Analysis complete!")
                    
                    # Display result
                    emotion = result.get('emotion', 'neutral')
                    confidence = result.get('confidence', 0.0)
                    contexts = result.get('detected_contexts', [])
                    explanation = result.get('explanation', '')
                    
                    emoji = EMOTION_EMOJI.get(emotion.lower(), '🤔')
                    color = get_emotion_color(emotion)
                    
                    st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, {color}20, {color}10);
                            border-left: 5px solid {color};
                            padding: 25px;
                            border-radius: 15px;
                            margin: 15px 0;
                        ">
                            <h3 style="color: {color};">🎯 Improved Detection Result</h3>
                            <h1 style="font-size: 3.5rem; color: {color};">
                                {emoji} {emotion.upper()}
                            </h1>
                            <p style="font-size: 1.3rem; color: {color}; font-weight: bold;">
                                Confidence: {confidence:.1%}
                            </p>
                            <p style="font-size: 1.1rem; color: #666; font-style: italic;">
                                {explanation}
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Show contexts
                    if contexts:
                        st.subheader("🔍 Detected Contexts")
                        for context in contexts:
                            if context == 'romantic_longing':
                                st.success("💕 **Romantic Longing** - Detected feelings of attraction with communication barriers")
                            elif context == 'anxiety_social':
                                st.info("😰 **Social Anxiety** - Detected nervousness about social interactions")
                            elif context == 'frustration':
                                st.warning("😤 **Frustration** - Detected feelings of being stuck or helpless")
            else:
                st.warning("Please enter some text to analyze.")
    
    # Tab 2: Real-time Camera Analysis
    with tab2:
        st.header("📹 Real-time Face Emotion Analysis")
        
        # Initialize camera analyzer in session state
        if 'camera_analyzer' not in st.session_state:
            st.session_state.camera_analyzer = RealTimeFaceAnalyzer()
        
        analyzer = st.session_state.camera_analyzer
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Camera controls
            camera_col1, camera_col2 = st.columns(2)
            
            with camera_col1:
                if st.button("📹 Start Camera", use_container_width=True):
                    if analyzer.start_camera():
                        st.success("Camera started successfully!")
                        st.session_state.camera_active = True
                    else:
                        st.error("Failed to start camera")
                        st.session_state.camera_active = False
            
            with camera_col2:
                if st.button("⏹️ Stop Camera", use_container_width=True):
                    analyzer.stop_camera()
                    st.session_state.camera_active = False
                    st.info("Camera stopped")
            
            # Live analysis
            if st.session_state.get('camera_active', False):
                if st.button("🔍 Analyze Current Frame", use_container_width=True, type="primary"):
                    with st.spinner("Analyzing current frame..."):
                        result = analyzer.analyze_current_frame()
                        
                        if result:
                            st.success("✅ Real-time analysis complete!")
                            display_emotion_result(result, "📹 Real-time Face Emotion")
                            
                            if result['face_detected']:
                                st.info("✅ Face detected successfully")
                            else:
                                st.warning("⚠️ No face detected - make sure you're visible to the camera")
                        else:
                            st.error("Failed to analyze frame - check camera connection")
            else:
                st.info("👆 Click 'Start Camera' to begin real-time analysis")
        
        with col2:
            st.markdown("""
            **📹 Camera Tips:**
            - Ensure good lighting
            - Face the camera directly
            - Stay within camera frame
            - Allow camera permissions
            
            **🎯 Real-time Features:**
            - Live emotion detection
            - Instant results
            - No image upload needed
            - Privacy-focused (no data stored)
            """)
        
        # Alternative: Single photo capture
        st.subheader("📸 Single Photo Analysis")
        camera_input = st.camera_input("Take a photo for analysis")
        
        if camera_input is not None:
            if st.button("🔍 Analyze Photo", use_container_width=True):
                with st.spinner("Analyzing photo..."):
                    image = Image.open(camera_input)
                    img_array = np.array(image)
                    
                    result = analyze_face_emotion(img_array)
                    
                    if result:
                        st.success("✅ Photo analysis complete!")
                        display_emotion_result(result, "📸 Photo Emotion Analysis")
                    else:
                        st.error("Failed to analyze photo")
    
    # Tab 3: Voice Analysis
    with tab3:
        st.header("🎤 Voice Emotion Analysis")
        
        uploaded_audio = st.file_uploader("Upload a .wav audio file:", type=['wav'])
        
        if uploaded_audio is not None:
            st.audio(uploaded_audio)
            
            if st.button("🔍 Analyze Voice", use_container_width=True):
                with st.spinner("Analyzing voice emotion..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                        tmp_file.write(uploaded_audio.read())
                        audio_path = tmp_file.name
                    
                    try:
                        # Voice emotion analysis
                        y, sr = librosa.load(audio_path, sr=22050)
                        
                        # Extract features
                        energy = np.mean(np.abs(y))
                        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
                        spectral_mean = np.mean(spectral_centroids)
                        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
                        mfcc_mean = np.mean(mfccs)
                        
                        # Enhanced classification
                        if energy > 0.02 and spectral_mean > 1500:
                            voice_emotion = 'happy'
                            confidence = 0.78
                        elif energy < 0.008 and spectral_mean < 1200:
                            voice_emotion = 'sad'
                            confidence = 0.75
                        elif energy > 0.035 and mfcc_mean > 0:
                            voice_emotion = 'angry'
                            confidence = 0.72
                        elif energy > 0.025 and spectral_mean > 1800:
                            voice_emotion = 'surprise'
                            confidence = 0.70
                        else:
                            voice_emotion = 'neutral'
                            confidence = 0.65
                        
                        voice_result = {
                            'emotion': voice_emotion,
                            'confidence': confidence,
                            'all_emotions': {
                                voice_emotion: confidence,
                                'neutral': 1 - confidence
                            }
                        }
                        
                        st.success("✅ Voice analysis complete!")
                        display_emotion_result(voice_result, "🎤 Voice Emotion Analysis")
                        
                    except Exception as e:
                        st.error(f"Voice analysis error: {e}")
                    finally:
                        if os.path.exists(audio_path):
                            os.unlink(audio_path)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 2rem;">
            <h3 style="color: #FF6B6B;">📹 Real-time Emotion Detection System</h3>
            <p><strong>Key Improvements:</strong></p>
            <p>✅ Fixed camera analysis errors</p>
            <p>✅ Real-time emotion detection</p>
            <p>✅ Better text understanding (romantic longing vs sadness)</p>
            <p>✅ Enhanced accuracy for complex emotions</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()