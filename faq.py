import os

# Must run before `import chromadb` (same as main.py when app starts from Streamlit).
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import pandas as pd
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from groq import APIStatusError
from dotenv import load_dotenv

load_dotenv()

# gpt-oss-120b on free/on_demand often exceeds TPM; use a small instant model unless overridden.
_DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"



path_to_faq_data = Path(__file__).parent / "app" / "resources" / "faq_data.csv"

chroma_Client = chromadb.Client()

groq_Client = Groq(api_key=os.getenv("GROQ_API_KEY"))

collection_name = "faqs"

ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

def ingest_faq_data_in_chromadb(path_to_faq_data: Path | str):
    if collection_name not in [collection.name for collection in chroma_Client.list_collections()]:
        collection = chroma_Client.create_collection(
        name = collection_name,
        embedding_function = ef
    )
        df = pd.read_csv(path_to_faq_data)
        documents = df["question"].tolist()
        metadatas = [{'answer': ans} for ans in df["answer"].tolist()]
        ids = [f"faq_{i}" for i in range(len(documents))]
        
        collection.add(
            documents = documents,
            metadatas = metadatas,
            ids = ids,
        )
        print(f"Collection {collection_name} created")
    else:
        print(f"Collection {collection_name} already exists")

def get_relevant_faq_from_chromadb(query: str):
    collection = chroma_Client.get_collection(name=collection_name, embedding_function=ef)
    results = collection.query(
        query_texts=[query],
        n_results=2,
    )
    # Check if the closest match is actually "close" enough
    # Distance of 0.0 is a perfect match; 1.0+ is usually irrelevant
    if results['distances'][0][0] > 0.6: 
        return None
        
    return results

def _truncate_context(text: str, max_chars: int = 6000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n…"


def _groq_model() -> str:
    return os.getenv("GROQ_MODEL") or _DEFAULT_GROQ_MODEL


def get_answer_from_groq(query: str, context: str):
    context = _truncate_context(context)
    prompt = f"""Answer using only the context. If missing, say "I don't know".

CONTEXT:
{context}

QUESTION: {query}"""
    completion = groq_Client.chat.completions.create(
        model=_groq_model(),
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ],
        max_tokens=512,
        temperature=0.2,
    )
    return completion.choices[0].message.content


def _faq_answer_without_llm(results) -> str:
    """Retrieved FAQ text is already natural language; use when Groq fails or to save tokens."""
    parts = [r.get("answer", "").strip() for r in results["metadatas"][0] if r.get("answer")]
    if not parts:
        return "I'm sorry, I couldn't find a clear answer for that."
    if len(parts) == 1:
        return parts[0]
    return "Here is what I found:\n\n" + "\n\n".join(f"• {p}" for p in parts)


def faq_chain(query: str):
    results = get_relevant_faq_from_chromadb(query=query)

    if results is None:
        return "I'm sorry, I don't have any information on that topic in my records."

    # Join with newlines to keep the context clean for the AI
    context = "\n\n".join([r.get('answer') for r in results['metadatas'][0]])
    
    print("Context retrieved from DB:\n", context)
    try:
        return get_answer_from_groq(query, context)
    except APIStatusError as e:
        # 413 / rate limits: still show helpful text on the Streamlit UI
        if getattr(e, "status_code", None) in (413, 429):
            return _faq_answer_without_llm(results)
        raise


if __name__ == "__main__":
    ingest_faq_data_in_chromadb(path_to_faq_data=path_to_faq_data)
    query = "how is bollywood movie made?"
    #query = "How long does it take to process a refund of the faulty products?"
    #results = query_faq_data_from_chromadb(query=query)
    answer = faq_chain(query=query)
    #print(results["documents"][0][0])
    #print(results["metadatas"][0][0]["answer"])
    print(answer)