import streamlit as st
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQ data
with open("faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)


# Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


questions = [preprocess_text(item["question"]) for item in faqs]

# Convert FAQ questions into TF-IDF vectors
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(questions)


# Find the best matching FAQ
def get_answer(user_question):
    cleaned_question = preprocess_text(user_question)

    if not cleaned_question:
        return "Please enter a question."

    user_vector = vectorizer.transform([cleaned_question])

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match_index = similarity_scores.argmax()
    best_score = similarity_scores[0][best_match_index]

    # Minimum similarity threshold
    if best_score < 0.20:
        return "Sorry, I couldn't find a suitable answer to your question."

    return faqs[best_match_index]["answer"]


# Streamlit UI
st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖"
)

st.title("🤖 College FAQ Chatbot")
st.write("Ask me a question about the college!")

user_question = st.text_input(
    "You:",
    placeholder="Example: What is the admission process?"
)

if st.button("Ask 🤖"):
    if user_question.strip():
        answer = get_answer(user_question)

        st.markdown("### 🤖 Chatbot")
        st.success(answer)
    else:
        st.warning("Please enter a question.")