import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
import random

# Load dataset
df = pd.read_csv("/content/chatbot_pre-defined_queries.csv")

# Extract queries and labels
X_train = df["query"]
y_train = df["intent"]

# Build ML pipeline (TF-IDF + Linear SVM)
model = make_pipeline(TfidfVectorizer(), SVC(kernel='linear', probability=True))

# Train model
model.fit(X_train, y_train)

# Predefined responses
responses = {
    "greeting": "Hello! How can I assist you?",
    "how_are_you": "I'm performing optimally. Thank you for asking!",
    "name": "I'm a machine learning-based chatbot.",
    "joke": "Debugging: Removing needles from a haystack while blindfolded!",
    "goodbye": "Goodbye! Have a productive day.",
    "capabilities": "I can chat, explain concepts, answer technical questions, share facts, puzzles, quizzes and more!",
    "thanks": "You're welcome!",
    "help": "Sure, I'm here to assist you.",
    "fact": "Honey never spoils. Archaeologists found 3000-year-old edible honey!",
    "puzzle": "I speak without a mouth and hear without ears. What am I?",
    "puzzle_answer": "The answer to the puzzle is: Echo.",
    "reasoning_question": "Every time it rains, the street gets wet. The street is not wet. What can you conclude? (Answer: Based on the statements, you can conclude that it has not rained. If it had rained, the street would be wet.)",
    "aptitude_question": "If a train travels 60 km/hr, how much distance will it cover in 45 minutes? Answer: 45 km.",
    "quiz_question": "Quiz: Who invented the light bulb? Answer: Thomas Edison.",
    "beauty_tips": "Drink plenty of water, sleep well, eat fruits, use sunscreen and moisturize daily!",
    "study_tips": "Follow time-table, take regular breaks, revise, and test yourself regularly.",
    "job_tips": "Build a good resume, practice interviews, learn communication skills, and build projects!",
    "compliment_girl": "You have an amazing personality and your confidence shines beautifully!",

    # Default catch-all
    "other": "I'm not sure I understood that. Could you rephrase?"
}

def chatbot_response(user_input):
    predicted_label = model.predict([user_input])[0]
    return responses.get(predicted_label, "I'm not sure I understood that.")

# Chat loop
print("Chatbot is ready! Type 'exit' to stop.")
while True:
    user_input = input("You: ").strip().lower()
    
    if user_input in ["exit", "quit", "bye"]:
        print("Chatbot: Goodbye!")
        break
    
    response = chatbot_response(user_input)
    print(f"Chatbot: {response}")