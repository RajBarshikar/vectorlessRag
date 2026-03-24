"""
FastAPI Web Server for Vectorless RAG.

Provides REST API endpoints for document indexing, querying, and tree
visualization, plus serves the static web UI.
"""

import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from app.rag_pipeline import RAGPipeline

# ─── App Setup ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Vectorless RAG",
    description="Reasoning-based RAG powered by PageIndex Technology",
    version="1.0.0",
)

# Ensure directories exist
os.makedirs("documents", exist_ok=True)
os.makedirs("data/trees", exist_ok=True)
os.makedirs("data/pages", exist_ok=True)

# Initialize RAG pipeline
pipeline = RAGPipeline()

# ─── Request/Response Models ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    doc_name: str | None = None

class QueryResponse(BaseModel):
    answer: str
    references: list
    retrieved_sections: list
    reasoning_trace: str

# ─── API Endpoints ──────────────────────────────────────────────────────────

@app.post("/api/index")
async def index_document(file: UploadFile = File(...)):
    """Upload and index a PDF document."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save uploaded file
    pdf_path = os.path.join("documents", file.filename)
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        tree = pipeline.index(pdf_path)
        doc_name = os.path.splitext(file.filename)[0]
        return {
            "status": "success",
            "doc_name": doc_name,
            "title": tree.get("title", doc_name),
            "description": tree.get("description", ""),
            "total_pages": tree.get("total_pages", 0),
            "total_nodes": _count_tree_nodes(tree.get("nodes", [])),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")


@app.post("/api/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """Ask a question about an indexed document."""
    try:
        # If no doc specified, use the first available
        doc_name = request.doc_name
        if not doc_name:
            docs = pipeline.list_documents()
            if not docs:
                raise HTTPException(status_code=400, detail="No documents indexed yet.")
            doc_name = docs[0]

        result = pipeline.query(request.question, doc_name)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/api/tree/{doc_name}")
async def get_tree(doc_name: str):
    """Get the hierarchical tree structure for a document."""
    try:
        tree = pipeline.get_tree(doc_name)
        return tree
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/documents")
async def list_documents():
    """List all indexed documents."""
    docs = pipeline.list_documents()
    result = []
    for doc_name in docs:
        try:
            tree = pipeline.get_tree(doc_name)
            result.append({
                "name": doc_name,
                "title": tree.get("title", doc_name),
                "description": tree.get("description", ""),
                "total_pages": tree.get("total_pages", 0),
            })
        except Exception:
            result.append({"name": doc_name, "title": doc_name})
    return {"documents": result}


# ─── Static Files & SPA ─────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_ui():
    """Serve the web UI."""
    return FileResponse("static/index.html")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _count_tree_nodes(nodes: list) -> int:
    count = len(nodes)
    for node in nodes:
        if "children" in node:
            count += _count_tree_nodes(node["children"])
    return count
