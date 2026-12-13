
import os
import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

FALLBACK_ANSWER = (
    "I could not find this information in the provided dataset."
)

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Similarity threshold (starting value; tune through testing)
MIN_SIMILARITY = 0.35


class RAGChatbot:

    def __init__(self, csv_path):

        self.csv_path = csv_path

        # Check API key
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is missing. "
                "Please add it to your .env file."
            )

        # Initialize Gemini client
        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        # Load Sentence Transformer
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        # Load and clean dataset
        self.load_dataset()

        # Create FAISS vector index
        self.create_vector_index()

    # -----------------------------------
    # 1. Load and clean dataset
    # -----------------------------------

    def load_dataset(self):

        df = pd.read_csv(self.csv_path)

        required_columns = {"question", "answer"}

        if not required_columns.issubset(df.columns):
            raise ValueError(
                "CSV must contain question and answer columns."
            )

        # Remove missing records
        df = df.dropna(
            subset=["question", "answer"]
        )

        # Convert values to strings and remove extra spaces
        df["question"] = (
            df["question"].astype(str).str.strip()
        )

        df["answer"] = (
            df["answer"].astype(str).str.strip()
        )

        # Remove empty records
        df = df[
            (df["question"] != "") &
            (df["answer"] != "")
        ]

        # Remove duplicate records
        df = df.drop_duplicates(
            subset=["question", "answer"]
        ).reset_index(drop=True)

        if df.empty:
            raise ValueError(
                "No valid records found in the dataset."
            )

        self.df = df

        # Convert rows into searchable documents
        self.documents = []

        for _, row in self.df.iterrows():

            document = (
                f"Question: {row['question']}\n"
                f"Answer: {row['answer']}"
            )

            self.documents.append(document)

    # -----------------------------------
    # 2. Generate embeddings
    # -----------------------------------

    def create_vector_index(self):

        embeddings = self.embedding_model.encode(
            self.documents,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        dimension = embeddings.shape[1]

        # Create FAISS index
        self.index = faiss.IndexFlatIP(
            dimension
        )

        # Add embeddings to index
        self.index.add(embeddings)

        print("FAISS index created successfully.")

    # -----------------------------------
    # 3. Retrieve relevant context
    # -----------------------------------

    def retrieve_context(self, user_question, top_k=3):

        query_embedding = self.embedding_model.encode(
            [user_question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        k = min(top_k, len(self.documents))

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append({
                "question": self.df.iloc[idx]["question"],
                "answer": self.df.iloc[idx]["answer"],
                "document": self.documents[idx],
                "score": float(score)
            })

        return results

    # -----------------------------------
    # 4. Generate answer using Gemini
    # -----------------------------------

    def generate_answer(self, user_question, results):

        # Check retrieval relevance
        if not results:
            return FALLBACK_ANSWER

        if results[0]["score"] < MIN_SIMILARITY:
            return FALLBACK_ANSWER

        # Prepare retrieved context
        context = "\n\n".join(
            result["document"]
            for result in results
        )

        prompt = f"""
You are a dataset-based question answering chatbot.

Follow these rules strictly:

1. Answer using ONLY the provided context.
2. Do not use your general knowledge.
3. Do not invent or assume information.
4. If the answer is not available in the context,
   respond exactly with:

{FALLBACK_ANSWER}

5. Keep the answer simple and clear.

Retrieved Context:
{context}

User Question:
{user_question}

Answer:
"""

        try:

            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={
                    "temperature": 0
                }
            )

            answer = response.text

            if answer:
                return answer.strip()

            return FALLBACK_ANSWER

        except Exception as e:

            print("Gemini API Error:", str(e))

            return (
                "Unable to generate an answer. "
                "Please check your Gemini API configuration "
                "and try again."
            )

    # -----------------------------------
    # 5. Complete RAG pipeline
    # -----------------------------------

    def ask_question(self, user_question):

        if not user_question.strip():
            return FALLBACK_ANSWER, []

        # Retrieve relevant dataset records
        results = self.retrieve_context(
            user_question,
            top_k=3
        )

        # Generate grounded answer
        answer = self.generate_answer(
            user_question,
            results
        )

        return answer, results
