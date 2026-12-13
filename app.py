
import streamlit as st
import pandas as pd
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RAG-Based Dataset Chatbot",
    page_icon="🤖",
    layout="wide"
)


# =====================================================
# 2. DATASET PATH
# =====================================================

DATASET_PATH = "data/college_faq.csv"


# =====================================================
# 3. PAGE HEADER
# =====================================================

st.title("🤖 RAG-Based Dataset Chatbot")

st.write(
    "Ask questions and get answers based only on "
    "the information in the uploaded dataset."
)

st.divider()


# =====================================================
# 4. LOAD DATASET
# =====================================================

@st.cache_data
def load_dataset():

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    # Normalize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    # Validate required columns
    required_columns = ["question", "answer"]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"CSV must contain '{column}' column."
            )

    # Remove empty questions and answers
    df = df.dropna(
        subset=["question", "answer"]
    ).copy()

    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    df = df[
        (df["question"] != "") &
        (df["answer"] != "")
    ].reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset has no valid FAQ records.")

    # Add optional columns if missing
    optional_columns = [
        "category",
        "subcategory",
        "intent",
        "keywords",
        "industry",
        "difficulty_level",
        "language"
    ]

    for column in optional_columns:

        if column not in df.columns:
            df[column] = ""

        df[column] = df[column].fillna("").astype(str)

    return df


# =====================================================
# 5. CREATE TF-IDF VECTOR DATABASE
# =====================================================

@st.cache_resource
def create_vector_database(search_text):

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=100000,
        sublinear_tf=True
    )

    document_vectors = vectorizer.fit_transform(
        search_text
    )

    return vectorizer, document_vectors


# =====================================================
# 6. INITIALIZE CHATBOT
# =====================================================

try:

    with st.spinner("Loading dataset and preparing chatbot..."):

        df = load_dataset()

        # Prepare searchable text
        search_text = (
            df["question"] + " " +
            df["keywords"] + " " +
            df["category"] + " " +
            df["subcategory"] + " " +
            df["intent"] + " " +
            df["industry"]
        ).tolist()

        vectorizer, document_vectors = (
            create_vector_database(search_text)
        )

except Exception as e:

    st.error(f"Error loading chatbot: {e}")

    st.info(
        "Please check data/college_faq.csv "
        "and make sure it contains Question and Answer columns."
    )

    st.stop()


# =====================================================
# 7. SIDEBAR
# =====================================================

st.sidebar.title("⚙️ Chatbot Settings")

st.sidebar.success("Dataset loaded successfully!")

st.sidebar.write(
    f"**Total FAQs:** {len(df):,}"
)

st.sidebar.write(
    f"**Dataset:** college_faq.csv"
)

st.sidebar.divider()

# Category filter
categories = sorted(
    df["category"].unique().tolist()
)

categories = [
    category for category in categories
    if category.strip()
]

selected_category = st.sidebar.selectbox(
    "Select Category",
    ["All Categories"] + categories
)

st.sidebar.divider()

if st.sidebar.button(
    "🗑️ Clear Chat",
    use_container_width=True
):

    st.session_state.messages = []
    st.rerun()


# =====================================================
# 8. DATASET STATISTICS
# =====================================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total FAQs",
    f"{len(df):,}"
)

col2.metric(
    "Total Categories",
    f"{len(categories)}"
)

col3.metric(
    "Industries",
    f"{df['industry'].nunique()}"
)

st.divider()


# =====================================================
# 9. RETRIEVAL FUNCTION
# =====================================================

def retrieve_answer(user_question):

    # Apply category filter
    if selected_category == "All Categories":

        filtered_indices = list(range(len(df)))

    else:

        filtered_indices = df.index[
            df["category"] == selected_category
        ].tolist()

    if not filtered_indices:
        return None, None

    # Convert question into vector
    question_vector = vectorizer.transform(
        [user_question]
    )

    # Select corresponding document vectors
    filtered_vectors = document_vectors[
        filtered_indices
    ]

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        question_vector,
        filtered_vectors
    ).flatten()

    # Find the most similar FAQ
    best_position = similarity_scores.argmax()

    best_index = filtered_indices[best_position]

    best_score = float(
        similarity_scores[best_position]
    )

    # Minimum similarity threshold
    if best_score < 0.08:
        return None, best_score

    # Retrieve matching FAQ
    best_match = df.iloc[best_index]

    return best_match, best_score


# =====================================================
# 10. CHAT INTERFACE
# =====================================================

st.subheader("💬 Chat with Your Dataset")

st.write(
    "Enter your question below to get an answer "
    "from the FAQ dataset."
)

# Initialize chat history
if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if message.get("source"):

                with st.expander("📚 View Source FAQ"):

                    st.write(
                        "**Question:**",
                        message["source"]["question"]
                    )

                    st.write(
                        "**Answer:**",
                        message["source"]["answer"]
                    )

                    st.write(
                        "**Category:**",
                        message["source"]["category"]
                    )

                    st.write(
                        "**Similarity Score:**",
                        f"{message['source']['score']:.2%}"
                    )


# =====================================================
# 11. PROCESS USER QUESTION
# =====================================================

user_question = st.chat_input(
    "Ask your question here..."
)

if user_question:

    # Display user question
    with st.chat_message("user"):

        st.markdown(user_question)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner("Searching the dataset..."):

            try:

                best_match, score = retrieve_answer(
                    user_question
                )

                if best_match is not None:

                    answer = best_match["answer"]

                    st.markdown(answer)

                    source = {
                        "question": best_match["question"],
                        "answer": best_match["answer"],
                        "category": best_match["category"],
                        "score": score
                    }

                    with st.expander("📚 View Source FAQ"):

                        st.write(
                            "**Question:**",
                            source["question"]
                        )

                        st.write(
                            "**Answer:**",
                            source["answer"]
                        )

                        st.write(
                            "**Category:**",
                            source["category"]
                        )

                        st.write(
                            "**Similarity Score:**",
                            f"{score:.2%}"
                        )

                else:

                    answer = (
                        "Sorry, I couldn't find a relevant "
                        "answer in the dataset. "
                        "Please try asking another question."
                    )

                    source = None

                    st.warning(answer)

                # Save assistant response
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "source": source
                    }
                )

            except Exception as e:

                error_message = (
                    f"An error occurred while processing "
                    f"your question: {e}"
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "source": None
                    }
                )


# =====================================================
# 12. EXAMPLE QUESTIONS
# =====================================================

st.divider()

st.subheader("💡 Example Questions")

st.markdown(
    """
    - Which payment methods are accepted?
    - How do I return an item?
    - How can I resolve a payment issue?
    - What should I do if my payment fails?
    - How can I contact customer support?
    """
)


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "RAG-Based Dataset Chatbot | "
    "Streamlit + TF-IDF + Cosine Similarity"
)


