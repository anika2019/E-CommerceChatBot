import os

# ChromaDB → OpenTelemetry uses protobuf; pure-Python impl avoids import crashes on some hosts (e.g. Streamlit Cloud + Py3.14).
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import streamlit as st
from router import router
from faq import faq_chain, ingest_faq_data_in_chromadb
from sql import sql_chain
from pathlib import Path


path_to_faq_data = Path(__file__).parent / "app" / "resources" / "faq_data.csv"
ingest_faq_data_in_chromadb(path_to_faq_data=path_to_faq_data)

def assistant_response(query: str):
    try:
        route = router(text=query).name
        if route == "faq":
            return faq_chain(query)
        if route == "product_support":
            return sql_chain(query)
        return f"I'm sorry, this route ({route}) is not implemented yet."
    except Exception as e:
        return (
            "Something went wrong while processing your request. "
            f"If you see API or rate-limit errors, set a smaller model in `.env`, e.g. "
            f"`GROQ_MODEL=llama-3.1-8b-instant`. Details: {e!s}"
        )

st.title("FAQ Bot")

query = st.chat_input("Enter your query")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"] ):
        st.markdown(message["content"])

if query:
    with st.chat_message("user"):
        st.markdown(query)
    st.session_state.messages.append({"role": "user", "content": query})
    response = assistant_response(query)
    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})
    
