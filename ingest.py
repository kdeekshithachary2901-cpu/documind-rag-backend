import os
import re
import json
import math
import time
import base64
import hashlib
import urllib.request
import urllib.parse
import fitz
import psycopg2
from pgvector.psycopg2 import register_vector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def get_db_connection():
    url = os.getenv("DATABASE_URL").strip().strip('"').strip("'")
    for attempt in range(3):
        try:
            conn = psycopg2.connect(url, connect_timeout=15, sslmode="require")
            register_vector(conn)
            return conn
        except psycopg2.OperationalError:
            if attempt == 2:
                raise
            time.sleep(2)

def fallback_embedding(text: str, dim: int = 768):
    vec = [0.0] * dim
    tokens = re.findall(r"\w+", text.lower()) or ["empty"]
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]

def ocr_page_image(page) -> str:
    try:
        pix = page.get_pixmap(dpi=150)
        img_b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
        payload = urllib.parse.urlencode({
            "base64Image": f"data:image/png;base64,{img_b64}",
            "language": "eng",
            "isOverlayRequired": "false"
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://ocr.space",
            data=payload,
            headers={"apikey": "helloworld", "User-Agent": "DocuMind/1.0"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            parsed = data.get("ParsedResults") or []
            return "\n".join(p.get("ParsedText", "") for p in parsed).strip()
    except Exception:
        return ""

def ingest_pdf(file_path: str, original_name: str):
    doc = fitz.open(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

    conn = get_db_connection()
    cur = conn.cursor()

    total_chunks = 0
    gemini_blocked = False

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        # Fallback to OCR if the PDF page is a scanned image (limit first 10 pages for speed)
        if not text and page_num <= 10:
            text = ocr_page_image(page)
        if not text:
            continue

        chunks = splitter.split_text(text)
        for chunk in chunks:
            if not gemini_blocked:
                try:
                    res = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=chunk,
                        config={"output_dimensionality": 768}
                    )
                    embedding = res.embeddings[0].values
                except Exception:
                    gemini_blocked = True
                    embedding = fallback_embedding(chunk)
            else:
                embedding = fallback_embedding(chunk)

            cur.execute(
                "INSERT INTO document_chunks (file_name, page_number, content, embedding) VALUES (%s, %s, %s, %s)",
                (original_name, page_num, chunk, str(embedding))
            )
            total_chunks += 1

    conn.commit()
    cur.close()
    conn.close()
    doc.close()

    if total_chunks == 0:
        raise ValueError("No readable text found in this PDF (it may be a scanned image PDF).")

    return total_chunks
