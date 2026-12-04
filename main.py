import os
import json
import tempfile
import traceback
import urllib.request
import urllib.error
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ingest import ingest_pdf, get_db_connection, fallback_embedding, client

app = FastAPI(title="DocuMind Hybrid RAG Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"status": "online", "service": "DocuMind Hybrid RAG Backend"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/documents")
def list_documents():
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT file_name, COUNT(*) AS chunks
            FROM document_chunks
            GROUP BY file_name
            ORDER BY MAX(id) DESC;
        """)
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return {
            "documents": [
                {"file_name": r[0], "chunks": r[1]}
                for r in rows
            ]
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{file_name}")
def delete_document(file_name: str):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM document_chunks WHERE file_name = %s;", (file_name,))
        conn.commit()
        cur.close()
        conn.close()
        return {"status": "deleted", "file_name": file_name}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            temp_path = tmp.name

        chunks_created = ingest_pdf(temp_path, file.filename)
        return {
            "status": "success",
            "file_name": file.filename,
            "chunks": chunks_created
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

def call_openrouter(prompt: str) -> str:
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY is missing in Render Environment.")

    models = [
        "google/gemma-3-27b-it:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "mistralai/mistral-small-3.1-24b-instruct:free"
    ]
    last_error = "Unknown OpenRouter error"

    for model_name in models:
        try:
            req_data = json.dumps({
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}]
            }).encode("utf-8")

            or_req = urllib.request.Request(
                "https://openrouter.ai",
                data=req_data,
                headers={
                    "Authorization": f"Bearer {openrouter_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "OpenAI/v1 PythonBindings/1.0",
                    "HTTP-Referer": "https://vercel.app",
                    "X-Title": "DocuMind AI"
                },
                method="POST"
            )
            with urllib.request.urlopen(or_req, timeout=35) as resp:
                or_data = json.loads(resp.read().decode("utf-8"))
                if "choices" in or_data and or_data["choices"]:
                    return or_data["choices"][0]["message"]["content"]
                last_error = f"{model_name}: {or_data}"
        except urllib.error.HTTPError as he:
            body = he.read().decode("utf-8", errors="ignore")
            last_error = f"{model_name} HTTP {he.code}: {body[:200]}"
        except Exception as ex:
            last_error = f"{model_name}: {str(ex)}"

    raise HTTPException(status_code=500, detail=f"OpenRouter failed: {last_error}")

@app.post("/ask")
async def ask_question(req: QueryRequest):
    try:
        try:
            q_res = client.models.embed_content(
                model="gemini-embedding-001",
                contents=req.question,
                config={"output_dimensionality": 768}
            )
            query_embedding = q_res.embeddings[0].values
        except Exception:
            query_embedding = fallback_embedding(req.question)

        conn = get_db_connection()
        cur = conn.cursor()
        # Hybrid Search: Vector Similarity + PostgreSQL Keyword Search (ts_rank)
        cur.execute(
            """
            WITH vector_matches AS (
                SELECT id, file_name, page_number, content,
                       ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS v_rank
                FROM document_chunks
                LIMIT 10
            ),
            keyword_matches AS (
                SELECT id, file_name, page_number, content,
                       ROW_NUMBER() OVER (ORDER BY ts_rank(content_tsv, plainto_tsquery('english', %s)) DESC) AS k_rank
                FROM document_chunks
                WHERE content_tsv @@ plainto_tsquery('english', %s)
                LIMIT 10
            )
            SELECT 
                COALESCE(v.file_name, k.file_name) AS file_name,
                COALESCE(v.page_number, k.page_number) AS page_number,
                COALESCE(v.content, k.content) AS content,
                (COALESCE(1.0 / (60 + v.v_rank), 0.0) + COALESCE(1.0 / (60 + k.k_rank), 0.0)) AS rrf_score
            FROM vector_matches v
            FULL OUTER JOIN keyword_matches k ON v.id = k.id
            ORDER BY rrf_score DESC
            LIMIT 4;
            """,
            (str(query_embedding), req.question, req.question)
        )
        rows = cur.fetchall()

        if not rows:
            cur.execute(
                "SELECT file_name, page_number, content, 0.015 AS rrf_score FROM document_chunks ORDER BY id ASC LIMIT 6;"
            )
            rows = cur.fetchall()

        cur.close()
        conn.close()

        if not rows:
            return {"answer": "No documents indexed yet. Please upload a PDF first.", "sources": []}

        context = "\n\n".join([f"[{r[0]} - Page {r[1]}]: {r[2]}" for r in rows])
        prompt = f"""Answer the question strictly using the provided context. Cite the file name and page number for every claim. If the answer is not in the context, say "I don't have enough information in the uploaded documents."

Context:
{context}

Question: {req.question}"""

        answer_text = call_openrouter(prompt)

        return {
            "answer": answer_text,
            "sources": [
                {"file": r[0], "page": r[1], "relevance_score": round(float(r[3]), 4), "snippet": r[2][:150] + "..."}
                for r in rows
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
