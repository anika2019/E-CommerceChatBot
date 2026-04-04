import sqlite3
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
import os
import re
from groq import Groq
from groq import APIStatusError
load_dotenv()

_DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"


def _groq_model() -> str:
    return os.getenv("GROQ_MODEL") or _DEFAULT_GROQ_MODEL


sqlite_Client = Groq(api_key=os.getenv("GROQ_API_KEY"))
dbPath = Path(__file__).parent / "db.sqlite"

sql_prompt = """You are an expert in understanding the database schema and generating SQL queries for a natural language question asked
pertaining to the data you have. The schema is provided in the schema tags. 
<schema> 
table: product 

fields: 
product_link - string (hyperlink to product)	
title - string (name of the product)	
brand - string (brand of the product)	
price - integer (price of the product in Indian Rupees)	
discount - float (discount on the product. 10 percent discount is represented as 0.1, 20 percent as 0.2, and such.)	
avg_rating - float (average rating of the product. Range 0-5, 5 is the highest.)	
total_ratings - integer (total number of ratings for the product)

</schema>
Make sure whenever you try to search for the brand name, the name can be in any case. 
So, make sure to use %LIKE% to find the brand in condition. Never use "ILIKE". 
Create a single SQL query for the question provided. 
The query should have all the fields in SELECT clause (i.e. SELECT *)

Just the SQL query is needed, nothing more. Always provide the SQL in between the <SQL></SQL> tags.
Always end the query with LIMIT 15 (or lower) unless the user explicitly asks for a count/aggregate of the entire table."""


comprehension_prompt = """You are an expert in understanding the context of the question and replying based on the data pertaining to the question provided. You will be provided with Question: and Data:. The data will be in the form of an array or a dataframe or dict. Reply based on only the data provided as Data for answering the question asked as Question. Do not write anything like 'Based on the data' or any other technical words. Just a plain simple natural language response.
The Data would always be in context to the question asked. For example is the question is “What is the average rating?” and data is “4.3”, then answer should be “The average rating for the product is 4.3”. So make sure the response is curated with the question and data. Make sure to note the column names to have some context, if needed, for your response.
There can also be cases where you are given an entire dataframe in the Data: field. Always remember that the data field contains the answer of the question asked. All you need to do is to always reply in the following format when asked about a product: 
Produt title, price in indian rupees, discount, and rating, and then product link. Take care that all the products are listed in list format, one line after the other. Not as a paragraph.
For example:
1. Campus Women Running Shoes: Rs. 1104 (35 percent off), Rating: 4.4 <link>
2. Campus Women Running Shoes: Rs. 1104 (35 percent off), Rating: 4.4 <link>
3. Campus Women Running Shoes: Rs. 1104 (35 percent off), Rating: 4.4 <link>

"""

def generate_sql_query(question):
    chat_completion = sqlite_Client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": sql_prompt,
            },
            {
                "role": "user",
                "content": question,
            }
        ],
        model=_groq_model(),
        temperature=0.2,
        max_tokens=512,
    )

    return chat_completion.choices[0].message.content




def get_data_from_sql(query: str):
    if query.strip().upper().startswith("SELECT"):
        with sqlite3.connect(dbPath) as conn:
            df = pd.read_sql_query(query, conn)
        return df
    else:
        return "Invalid query"

def _trim_sql_context(records: list, max_rows: int = 12, max_field_len: int = 280) -> list:
    """Keep Groq requests small: free/on-demand tiers have low TPM limits."""
    out = []
    for row in records[:max_rows]:
        trimmed = {}
        for key, val in row.items():
            s = "" if val is None else str(val)
            if len(s) > max_field_len:
                s = s[:max_field_len] + "…"
            trimmed[key] = s
        out.append(trimmed)
    return out


def data_comprehension(question, context):
    chat_completion = sqlite_Client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": comprehension_prompt,
            },
            {
                "role": "user",
                "content": f"QUESTION: {question}. DATA: {context}",
            }
        ],
        model=_groq_model(),
        temperature=0.2,
        max_tokens=1024,
    )

    return chat_completion.choices[0].message.content


def _format_products_plain(records: list) -> str:
    """Natural-language listing without LLM when Groq rate-limits."""
    if not records:
        return "No matching products were found."
    lines = []
    for i, row in enumerate(records, start=1):
        title = row.get("title") or "Product"
        price = row.get("price")
        disc = row.get("discount")
        rating = row.get("avg_rating")
        link = row.get("product_link") or ""
        pct = int(float(disc) * 100) if disc is not None else None
        disc_s = f"{pct} percent off" if pct is not None else "no discount info"
        lines.append(
            f"{i}. {title}: Rs. {price} ({disc_s}), Rating: {rating}\n   {link}"
        )
    return "\n".join(lines)


def sql_chain(question):
    try:
        sql_query = generate_sql_query(question)
    except APIStatusError as e:
        if getattr(e, "status_code", None) in (413, 429):
            return (
                "The AI service hit a usage limit while building your search. "
                "Set `GROQ_MODEL=llama-3.1-8b-instant` in your `.env` (or upgrade Groq billing), then try again."
            )
        raise
    pattern = "<SQL>(.*?)</SQL>"
    matches = re.findall(pattern, sql_query, re.DOTALL)

    if len(matches) == 0:
        return "Sorry, LLM is not able to generate a query for your question"

    print(matches[0].strip())

    response = get_data_from_sql(query=matches[0].strip())
    if response is None:
        return "Sorry, there was a problem executing SQL query"

    records = response.to_dict(orient='records')
    context = _trim_sql_context(records)

    try:
        return data_comprehension(question, context)
    except APIStatusError as e:
        if getattr(e, "status_code", None) in (413, 429):
            return _format_products_plain(context)
        raise



if __name__ == "__main__":
    question = "Show top 3 shoes in descending order of rating"
    answer = sql_chain(question)
    print(answer)