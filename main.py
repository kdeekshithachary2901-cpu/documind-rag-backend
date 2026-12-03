import os
import shutil
import traceback
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv
from ingest import ingest_pdf, get_db_connection

load_dotenv()
app = FastAPI(title="DocuMind Cloud RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class QueryRequest(BaseModel):
    question: str

@app.get("/")
def health_check():
    return {"status": "online", "service": "DocuMind Hybrid RAG Backend"}

@app.get("/documents")
def list_documents():
    """Returns a list of all uploaded PDFs and how many chunks each has."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT file_name, COUNT(*) as total_chunks
        FROM document_chunks
        GROUP BY file_name
        ORDER BY file_name;
        """
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return {"documents": [{"file_name": r[0], "chunks": r[1]} for r in rows]}

@app.delete("/documents/{file_name}")
def delete_document(file_name: str):
    """Deletes all chunks belonging to a specific PDF."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM document_chunks WHERE file_name = %s;", (file_name,))
    deleted_count = cur.rowcount
    conn.commit()
    cur.close()
    conn.close()
    return {"status": "deleted", "file_name": file_name, "chunks_removed": deleted_count}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    temp_path = f"temp_{file.filename}"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        chunks_created = ingest_pdf(temp_path, file.filename)
        return {"status": "success", "filename": file.filename, "chunks_indexed": chunks_created}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/ask")
async def ask_question(req: QueryRequest):
    try:
        q_res = client.models.embed_content(
            model="gemini-embedding-001",
            contents=req.question,
            config={"output_dimensionality": 768}
        )
        query_embedding = q_res.embeddings[0].values

        conn = get_db_connection()
        cur = conn.cursor()
        # Hybrid Search: Combines Vector Similarity + PostgreSQL Keyword Search (ts_rank)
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
        cur.close()
        conn.close()

        if not rows:
            return {"answer": "No documents indexed yet. Please upload a PDF first.", "sources": []}

        context = "\n\n".join([f"[{r[0]} - Page {r[1]}]: {r[2]}" for r in rows])
        prompt = f"""Answer the question strictly using the provided context. Cite the file name and page number for every claim. If the answer is not in the context, say "I don't have enough information in the uploaded documents."

Context:
{context}

Question: {req.question}"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        return {
            "answer": response.text,
            "sources": [
                {"file": r[0], "page": r[1], "relevance_score": round(float(r[3]), 4), "snippet": r[2][:150] + "..."}
                for r in rows
            ]
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))