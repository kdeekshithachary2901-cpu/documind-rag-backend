import os
import re
import math
import time
import hashlib
import fitz
import psycopg2
from psycopg2.extras import execute_values
from pgvector.psycopg2 import register_vector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

def get_db_connection():
    url = os.getenv("DATABASE_URL").strip().strip('"').strip("'")
    for attempt in range(2):
        try:
            conn = psycopg2.connect(url, connect_timeout=8, sslmode="require")
            register_vector(conn)
            return conn
        except psycopg2.OperationalError:
            if attempt == 1:
                raise
            time.sleep(1)

def fallback_embedding(text: str, dim: int = 768):
    vec = [0.0] * dim
    tokens = re.findall(r"\w+", text.lower()) or ["empty"]
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]

def ingest_pdf(file_path: str, original_name: str):
    doc = fitz.open(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

    rows_to_insert = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue
        for chunk in splitter.split_text(text):
            rows_to_insert.append((original_name, page_num, chunk, str(fallback_embedding(chunk))))

    doc.close()

    if not rows_to_insert:
        raise ValueError("This PDF contains scanned images only (no selectable text). Please upload a text-based PDF.")

    conn = get_db_connection()
    cur = conn.cursor()
    execute_values(
        cur,
        "INSERT INTO document_chunks (file_name, page_number, content, embedding) VALUES %s",
        rows_to_insert
    )
    conn.commit()
    cur.close()
    conn.close()

    return len(rows_to_insert)
   
