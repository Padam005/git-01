"""
Improved Emotion Detection with Better Context Understanding
Handles complex emotions and romantic/social contexts more accurately
"""

import re
import numpy as np
from transformers import pipeline
import warnings
warnings.filterwarnings('ignore')

class ImprovedTextEmotionDetector:
    """Improved text emotion detector with context awareness and emotion refinement."""
    
    def __init__(self):
        self.classifier = None
        self.sentiment_classifier = None
        
        # Enhanced emotion mapping with context-aware categories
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
        
        # Context patterns for better emotion detection
        self.context_patterns = {
            'romantic_longing': [
                r'\b(like|love|crush|attracted)\b.*\b(girl|boy|person|someone)\b',
                r'\b(unable|can\'t|cannot)\b.*\b(talk|speak|approach)\b',
                r'\b(shy|nervous|scared)\b.*\b(talk|approach|speak)\b',
                r'\b(always|constantly)\b.*\b(think|thoughts|mind)\b',
                r'\b(miss|longing|yearn)\b.*\b(her|him|them)\b'
            ],
            'anxiety_social': [
                r'\b(nervous|anxious|worried)\b.*\b(social|people|talk)\b',
                r'\b(afraid|scared|fear)\b.*\b(rejection|embarrass)\b',
                r'\b(what if|worried about)\b',
                r'\b(overthink|overthinking)\b'
            ],
            'frustration': [
                r'\b(frustrated|annoyed|irritated)\b',
                r'\b(why can\'t|unable to|can\'t seem)\b',
                r'\b(stuck|trapped|helpless)\b'
            ],
            'hope_optimism': [
                r'\b(hope|hoping|wish|dream)\b',
                r'\b(maybe|perhaps|possibly)\b.*\b(chance|opportunity)\b',
                r'\b(positive|optimistic|confident)\b'
            ]
        }
        
        # Emotion refinement rules
        self.refinement_rules = {
            'romantic_longing': {
                'primary_emotion': 'longing',
                'secondary_emotions': ['nervous', 'hopeful', 'excited'],
                'confidence_boost': 0.15
            },
            'anxiety_social': {
                'primary_emotion': 'anxious',
                'secondary_emotions': ['nervous', 'worried'],
                'confidence_boost': 0.10
            },
            'frustration': {
                'primary_emotion': 'frustrated',
                'secondary_emotions': ['angry', 'disappointed'],
                'confidence_boost': 0.12
            }
        }
    
    def _load_models(self):
        """Load emotion and sentiment classification models."""
        if self.classifier is None:
            print("Loading improved emotion classification models...")
            self.classifier = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                return_all_scores=True
            )
            
            # Load sentiment classifier for additional context
            self.sentiment_classifier = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                return_all_scores=True
            )
    
    def preprocess_text(self, text):
        """Enhanced text preprocessing with context preservation."""
        # Basic cleaning while preserving emotional context
        text = text.strip().lower()
        
        # Fix common contractions
        contractions = {
            "can't": "cannot",
            "won't": "will not",
            "n't": " not",
            "'m": " am",
            "'re": " are",
            "'ve": " have",
            "'ll": " will",
            "'d": " would"
        }
        
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        # Remove excessive punctuation but keep emotional indicators
        text = re.sub(r'[!]{3,}', '!!!', text)
        text = re.sub(r'[?]{3,}', '???', text)
        text = re.sub(r'\.{3,}', '...', text)
        
        return text
    
    def detect_context(self, text):
        """Detect emotional context using pattern matching."""
        detected_contexts = []
        
        for context_type, patterns in self.context_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    detected_contexts.append(context_type)
                    break  # One match per context type is enough
        
        return detected_contexts
    
    def refine_emotion_with_context(self, base_emotions, contexts, text):
        """Refine emotion predictions based on detected contexts."""
        if not contexts:
            return base_emotions
        
        refined_emotions = base_emotions.copy()
        
        for context in contexts:
            if context in self.refinement_rules:
                rule = self.refinement_rules[context]
                primary_emotion = rule['primary_emotion']
                confidence_boost = rule['confidence_boost']
                
                # Add or boost the contextually appropriate emotion
                if primary_emotion not in refined_emotions:
                    refined_emotions[primary_emotion] = 0.0
                
                refined_emotions[primary_emotion] += confidence_boost
                
                # Reduce confidence in potentially incorrect emotions
                if context == 'romantic_longing':
                    # Reduce sadness if it's actually romantic longing
                    if 'sadness' in refined_emotions:
                        refined_emotions['sadness'] *= 0.6
                    if 'sad' in refined_emotions:
                        refined_emotions['sad'] *= 0.6
        
        # Normalize scores
        total_score = sum(refined_emotions.values())
        if total_score > 0:
            refined_emotions = {k: v/total_score for k, v in refined_emotions.items()}
        
        return refined_emotions
    
    def classify_emotion(self, text):
        """
        Classify emotion with improved context awareness.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: {
                'emotion': str,
                'confidence': float,
                'all_scores': dict,
                'detected_contexts': list,
                'explanation': str
            }
        """
        self._load_models()
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        if not processed_text.strip():
            return {
                'emotion': 'neutral',
                'confidence': 0.5,
                'all_scores': {'neutral': 0.5},
                'detected_contexts': [],
                'explanation': 'Empty or very short text'
            }
        
        # Get base emotion predictions
        emotion_results = self.classifier(processed_text)
        
        # Handle different return formats from transformers pipeline
        if isinstance(emotion_results, list) and len(emotion_results) > 0:
            if isinstance(emotion_results[0], list):
                # If nested list, take first element
                emotion_results = emotion_results[0]
            base_emotions = {result['label'].lower(): result['score'] for result in emotion_results}
        else:
            # Fallback if no results
            base_emotions = {'neutral': 1.0}
        
        # Map emotions to standard names
        mapped_emotions = {}
        for emotion, score in base_emotions.items():
            mapped_emotion = self.emotion_mapping.get(emotion, emotion)
            if mapped_emotion in mapped_emotions:
                mapped_emotions[mapped_emotion] = max(mapped_emotions[mapped_emotion], score)
            else:
                mapped_emotions[mapped_emotion] = score
        
        # Detect contexts
        detected_contexts = self.detect_context(text)
        
        # Refine emotions based on context
        refined_emotions = self.refine_emotion_with_context(mapped_emotions, detected_contexts, text)
        
        # Get dominant emotion
        dominant_emotion = max(refined_emotions.items(), key=lambda x: x[1])
        
        # Generate explanation
        explanation = self._generate_explanation(dominant_emotion[0], detected_contexts, text)
        
        # Confidence calibration
        confidence = dominant_emotion[1]
        text_length_factor = min(len(processed_text) / 50, 1.0)
        context_boost = 0.1 if detected_contexts else 0.0
        confidence = confidence * (0.7 + 0.2 * text_length_factor + context_boost)
        confidence = min(confidence, 0.95)  # Cap at 95%
        
        return {
            'emotion': dominant_emotion[0],
            'confidence': confidence,
            'all_scores': refined_emotions,
            'detected_contexts': detected_contexts,
            'explanation': explanation
        }
    
    def _generate_explanation(self, emotion, contexts, text):
        """Generate explanation for the emotion classification."""
        explanations = {
            'longing': "Detected romantic longing - feelings of attraction with inability to express them",
            'anxious': "Detected social anxiety - nervousness about social interactions",
            'frustrated': "Detected frustration - feeling stuck or unable to achieve desired outcome",
            'nervous': "Detected nervousness - anxiety about social situations or outcomes",
            'hopeful': "Detected hope - positive expectations despite current challenges"
        }
        
        if emotion in explanations:
            return explanations[emotion]
        
        if contexts:
            context_explanations = {
                'romantic_longing': "Context suggests romantic feelings with communication barriers",
                'anxiety_social': "Context suggests social anxiety or nervousness",
                'frustration': "Context suggests frustration with current situation"
            }
            
            for context in contexts:
                if context in context_explanations:
                    return context_explanations[context]
        
        return f"Standard emotion classification: {emotion}"

def test_improved_detection():
    """Test the improved emotion detection with your example."""
    detector = ImprovedTextEmotionDetector()
    
    test_cases = [
        "i like a girl but unable to talk her, due to this she always remains in my thoughts",
        "I have a crush on someone but I'm too shy to approach them",
        "I'm really sad about losing my job",
        "I'm so angry about this situation",
        "I'm nervous about the presentation tomorrow",
        "I hope she notices me someday",
        "I'm frustrated because I can't express my feelings"
    ]
    
    print("IMPROVED EMOTION DETECTION TEST")
    print("=" * 60)
    
    for text in test_cases:
        result = detector.classify_emotion(text)
        
        print(f"\nText: '{text}'")
        print(f"Emotion: {result['emotion'].upper()}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"Contexts: {result['detected_contexts']}")
        print(f"Explanation: {result['explanation']}")
        print(f"All scores: {result['all_scores']}")
        print("-" * 40)

if __name__ == "__main__":
    test_improved_detection()