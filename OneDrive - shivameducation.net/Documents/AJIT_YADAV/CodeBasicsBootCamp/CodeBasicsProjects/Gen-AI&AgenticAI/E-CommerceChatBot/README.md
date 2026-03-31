# E-commerce Chatbot

Streamlit chatbot that routes user queries to:
- `faq_chain` for FAQ-style responses
- `sql_chain` for product support queries over `db.sqlite`

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Set environment variables in `.env`:
   - `GROQ_API_KEY=...`
   - `GROQ_MODEL=...`
4. Run:
   - `streamlit run main.py`

## Deploy on Streamlit Cloud

1. Push this folder to a GitHub repo (`E-commercechatbot`).
2. In Streamlit Cloud, create a new app:
   - Repository: `E-commercechatbot`
   - Main file path: `main.py`
3. Add Secrets in Streamlit Cloud settings:
   - `GROQ_API_KEY`
   - `GROQ_MODEL`
4. Deploy.
