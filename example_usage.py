"""
Simple example showing how to use the classify_text_emotion function.
"""

from emotion_detection import classify_text_emotion

# Example 1: Single text classification
print("Example 1: Single text classification")
print("-" * 50)
text = "I am so happy today!"
emotion = classify_text_emotion(text)
print(f"Result: '{text}' is classified as '{emotion}'\n")

# Example 2: Multiple texts
print("\nExample 2: Batch classification")
print("-" * 50)
texts = [
    "This movie was terrible!",
    "I'm excited about the weekend.",
    "The meeting was just okay, nothing special."
]

for text in texts:
    emotion = classify_text_emotion(text)
    print()

# Example 3: Using in a chatbot scenario
print("\nExample 3: Simulated chatbot interaction")
print("-" * 50)
user_messages = [
    "I'm really frustrated with this software bug.",
    "Thank you so much for your help!",
    "I don't really care either way."
]

for msg in user_messages:
    emotion = classify_text_emotion(msg)
    # You could use this emotion to trigger appropriate responses
    if emotion == 'anger':
        response = "I understand your frustration. Let me help you resolve this."
    elif emotion == 'joy':
        response = "I'm glad I could help! Is there anything else you need?"
    else:
        response = "I see. How can I assist you further?"
    
    print(f"Chatbot Response: {response}\n")
