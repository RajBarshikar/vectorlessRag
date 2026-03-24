"""
RAG Pipeline — Orchestrates the full Vectorless RAG workflow.

Ties together: Document Indexer → Tree Search Retriever → Answer Generator
for a complete reasoning-based RAG experience without vector databases.
"""

import os
import json
from app.indexer import index_document, load_config
from app.retriever import load_tree, load_pages, tree_search
from app.generator import generate_answer


class RAGPipeline:
    """
    End-to-end Vectorless RAG pipeline.

    Usage:
        pipeline = RAGPipeline()
        pipeline.index("path/to/document.pdf")
        result = pipeline.query("What is the transformer architecture?")
        print(result["answer"])
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.model = self.config.get("model", "gpt-4o-2024-11-20")
        self._current_doc = None
        self._current_tree = None
        self._current_pages = None

    def index(self, pdf_path: str) -> dict:
        """
        Index a PDF document: extract pages and build tree structure.
        Returns the tree index.
        """
        tree = index_document(pdf_path, "config.yaml")
        doc_name = os.path.splitext(os.path.basename(pdf_path))[0]
        self._current_doc = doc_name
        self._current_tree = tree
        self._current_pages = None  # Will lazy-load
        return tree

    def load_document(self, doc_name: str):
        """Load a previously indexed document."""
        self._current_tree = load_tree(doc_name)
        self._current_pages = load_pages(doc_name)
        self._current_doc = doc_name

    def query(self, question: str, doc_name: str = None) -> dict:
        """
        Query the indexed document.

        Args:
            question: User's question
            doc_name: Optional document name (uses current doc if not specified)

        Returns:
            Dict with answer, references, retrieved_sections, reasoning_trace
        """
        if doc_name:
            self.load_document(doc_name)
        elif not self._current_doc:
            raise ValueError("No document loaded. Call index() or load_document() first.")

        # Ensure pages are loaded
        if self._current_pages is None:
            self._current_pages = load_pages(self._current_doc)

        # Step 1: Reasoning-based tree search retrieval
        print(f"[*] Searching for relevant sections...")
        retrieved_sections = tree_search(
            query=question,
            tree=self._current_tree,
            pages=self._current_pages,
            model=self.model,
        )
        print(f"   Found {len(retrieved_sections)} relevant section(s)")

        for section in retrieved_sections:
            print(f"   > {section['title']} (pages {section['start_page']}-{section['end_page']})")

        # Step 2: Generate grounded answer
        print(f"[*] Generating answer...")
        doc_title = self._current_tree.get("title", self._current_doc)
        result = generate_answer(
            query=question,
            retrieved_sections=retrieved_sections,
            model=self.model,
            doc_title=doc_title,
        )

        # Add retrieved sections to result
        result["retrieved_sections"] = [
            {
                "title": s["title"],
                "pages": f"{s['start_page']}-{s['end_page']}",
                "summary": s.get("summary", ""),
                "relevance_reasoning": s.get("relevance_reasoning", ""),
            }
            for s in retrieved_sections
        ]

        return result

    def get_tree(self, doc_name: str = None) -> dict:
        """Get the tree structure for a document."""
        if doc_name:
            return load_tree(doc_name)
        if self._current_tree:
            return self._current_tree
        raise ValueError("No document loaded.")

    def list_documents(self) -> list[str]:
        """List all indexed documents."""
        trees_dir = os.path.join("data", "trees")
        if not os.path.exists(trees_dir):
            return []
        return [
            f.replace("_tree.json", "")
            for f in os.listdir(trees_dir)
            if f.endswith("_tree.json")
        ]
