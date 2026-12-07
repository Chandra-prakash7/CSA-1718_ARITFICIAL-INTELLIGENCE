from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Knowledge base of question-response pairs
qa_pairs = {
    "hello": "Hello! How can I assist you today?",
    "how are you": "I am fine, thank you! How are you doing?",
    "what is ai": "Artificial Intelligence is the simulation of human intelligence by machines.",
    "bye": "Goodbye! Have a nice day!"
}

questions = list(qa_pairs.keys())
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

def chatbot_response(user_query):
    query_vec = vectorizer.transform([user_query])
    similarity = cosine_similarity(query_vec, X)
    best_match_idx = similarity.argmax()
    return qa_pairs[questions[best_match_idx]]

# Test Chatbot
queries = ["hi, hello", "tell me what is ai", "bye"]
for q in queries:
    print(f"User: {q}")
    print(f"Chatbot: {chatbot_response(q)}\n")
