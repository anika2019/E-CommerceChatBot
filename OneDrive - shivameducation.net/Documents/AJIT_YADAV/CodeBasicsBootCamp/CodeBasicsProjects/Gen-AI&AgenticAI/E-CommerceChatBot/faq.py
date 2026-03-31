import pandas as pd
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()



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

def get_answer_from_groq(query: str, context: str):
    prompt = f'''Given the following context and question, generate answer based on this context only.
    If the answer is not found in the context, kindly state "I don't know". Don't try to make up an answer.
    
    CONTEXT: {context}
    
    QUESTION: {query}
    '''
    completion = groq_Client.chat.completions.create(
        model=os.getenv("GROQ_MODEL"),
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ]
    )
    return completion.choices[0].message.content


def faq_chain(query: str):
    results = get_relevant_faq_from_chromadb(query=query)

    if results is None:
        return "I'm sorry, I don't have any information on that topic in my records."

    # Join with newlines to keep the context clean for the AI
    context = "\n\n".join([r.get('answer') for r in results['metadatas'][0]])
    
    print("Context retrieved from DB:\n", context)
    answer = get_answer_from_groq(query, context)
    return answer


if __name__ == "__main__":
    ingest_faq_data_in_chromadb(path_to_faq_data=path_to_faq_data)
    query = "how is bollywood movie made?"
    #query = "How long does it take to process a refund of the faulty products?"
    #results = query_faq_data_from_chromadb(query=query)
    answer = faq_chain(query=query)
    #print(results["documents"][0][0])
    #print(results["metadatas"][0][0]["answer"])
    print(answer)