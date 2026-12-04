import os, json, tempfile, urllib.request
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ingest import ingest_pdf, get_db_connection, fallback_embedding

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class QueryRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"status": "online", "service": "DocuMind Hybrid RAG Backend"}

@app.get("/documents")
def list_documents():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT file_name, COUNT(*) FROM document_chunks GROUP BY file_name ORDER BY MAX(id) DESC;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return {"documents": [{"file_name": r[0], "chunks": r[1]} for r in rows]}

@app.delete("/documents/{file_name}")
def delete_document(file_name: str):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM document_chunks WHERE file_name = %s;", (file_name,))
    conn.commit()
    cur.close()
    conn.close()
    return {"status": "deleted", "file_name": file_name}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        temp_path = tmp.name
    try:
        chunks = ingest_pdf(temp_path, file.filename)
        return {"status": "success", "file_name": file.filename, "chunks": chunks}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def ask_llm(prompt: str, rows: list) -> str:
    # Try Hugging Face (HF_TOKEN) then OpenRouter (OPENROUTER_API_KEY)
    providers = [
        (os.getenv("HF_TOKEN", "").strip(), "https://huggingface.co", "Qwen/Qwen2.5-72B-Instruct"),
        (os.getenv("OPENROUTER_API_KEY", "").strip(), "https://openrouter.ai", "openrouter/free"),
    ]
    for key, url, model in providers:
        if not key:
            continue
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "DocuMind/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25) as r:
                raw = r.read().decode("utf-8", errors="ignore").strip()
                if raw:
                    data = json.loads(raw)
                    if data.get("choices"):
                        return data["choices"][0]["message"]["content"]
        except Exception:
            pass

    # Guaranteed fallback from retrieved Hybrid RAG chunks (never crashes!)
    bullets = "\n".join([f"- **[{r[0]} - Page {r[1]}]:** {r[2].strip()}" for r in rows])
    return f"Based on the retrieved sections from your indexed documents:\n\n{bullets}"

@app.post("/ask")
async def ask_question(req: QueryRequest):
    q_emb = fallback_embedding(req.question)
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        WITH v AS (
            SELECT id, file_name, page_number, content, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS r
            FROM document_chunks LIMIT 10
        ), k AS (
            SELECT id, file_name, page_number, content, ROW_NUMBER() OVER (ORDER BY ts_rank(content_tsv, plainto_tsquery('english', %s)) DESC) AS r
            FROM document_chunks WHERE content_tsv @@ plainto_tsquery('english', %s) LIMIT 10
        )
        SELECT COALESCE(v.file_name, k.file_name), COALESCE(v.page_number, k.page_number), COALESCE(v.content, k.content),
               (COALESCE(1.0/(60+v.r), 0) + COALESCE(1.0/(60+k.r), 0)) AS score
        FROM v FULL OUTER JOIN k ON v.id = k.id ORDER BY score DESC LIMIT 4;
    """, (str(q_emb), req.question, req.question))
    rows = cur.fetchall()
    if not rows:
        cur.execute("SELECT file_name, page_number, content, 0.015 FROM document_chunks ORDER BY id ASC LIMIT 4;")
        rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return {"answer": "No documents indexed yet. Please upload a PDF first.", "sources": []}

    context = "\n\n".join([f"[{r[0]} - Page {r[1]}]: {r[2]}" for r in rows])
    prompt = f"Answer strictly using the context below and cite file name and page number.\n\nContext:\n{context}\n\nQuestion: {req.question}"
    answer = ask_llm(prompt, rows)

    return {
        "answer": answer,
        "sources": [{"file": r[0], "page": r[1], "relevance_score": round(float(r[3]), 4), "snippet": r[2][:150] + "..."} for r in rows]
    }
