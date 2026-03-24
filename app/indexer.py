"""
Document Indexer — Builds PageIndex hierarchical tree from PDFs.

Uses PyMuPDF to extract page text and the PageIndex library to build
a hierarchical "Table of Contents" tree structure for reasoning-based retrieval.
"""

import os
import json
import fitz  # PyMuPDF
import yaml
import litellm
from dotenv import load_dotenv

load_dotenv()

# ─── Configuration ───────────────────────────────────────────────────────────

def load_config(config_path="config.yaml"):
    """Load PageIndex configuration from YAML."""
    default_config = {
        "model": "gpt-4o-2024-11-20",
        "toc_check_page_num": 20,
        "max_page_num_each_node": 10,
        "max_token_num_each_node": 20000,
        "if_add_node_id": "yes",
        "if_add_node_summary": "yes",
        "if_add_doc_description": "yes",
        "if_add_node_text": "yes",
    }
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            user_config = yaml.safe_load(f)
            if user_config:
                default_config.update(user_config)
    return default_config


# ─── PDF Text Extraction ────────────────────────────────────────────────────

def extract_pages_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text content from each page of a PDF.
    Returns a list of dicts: [{"page": 1, "text": "..."}, ...]
    """
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text")
        pages.append({
            "page": i + 1,
            "text": text.strip()
        })
    doc.close()
    return pages


def save_pages(pages: list[dict], output_dir: str, doc_name: str):
    """Save extracted page texts to JSON."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{doc_name}_pages.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pages, f, indent=2, ensure_ascii=False)
    return output_path


# ─── Tree Index Builder ─────────────────────────────────────────────────────

def _call_llm(prompt: str, model: str, system_prompt: str = None) -> str:
    """Call LLM via litellm."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = litellm.completion(
        model=model,
        messages=messages,
        api_key=os.getenv("CHATGPT_API_KEY"),
        temperature=0.0,
    )
    return response.choices[0].message.content


def _build_toc_from_pages(pages: list[dict], config: dict) -> dict:
    """
    Build a hierarchical Table-of-Contents tree from extracted page texts.
    This is the core PageIndex algorithm: using LLM reasoning to identify
    document structure and build a navigable tree index.
    """
    model = config["model"]

    # Step 1: Analyze the first N pages for existing TOC
    toc_check_pages = min(config["toc_check_page_num"], len(pages))
    first_pages_text = "\n\n---PAGE BREAK---\n\n".join(
        [f"[Page {p['page']}]\n{p['text']}" for p in pages[:toc_check_pages]]
    )

    toc_detection_prompt = f"""Analyze the following pages from a document and determine if there is an explicit Table of Contents.
If a TOC exists, extract it. If not, analyze the content structure (headings, sections, topics) to infer a logical TOC.

Document pages:
{first_pages_text}

Total pages in document: {len(pages)}

Respond with a JSON object with this structure:
{{
    "has_explicit_toc": true/false,
    "toc_entries": [
        {{
            "title": "Section title",
            "level": 1,
            "start_page": 1
        }},
        ...
    ]
}}

Only respond with valid JSON, no other text."""

    toc_response = _call_llm(toc_detection_prompt, model)
    try:
        # Clean potential markdown code fences
        cleaned = toc_response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
        toc_data = json.loads(cleaned)
    except json.JSONDecodeError:
        toc_data = {"has_explicit_toc": False, "toc_entries": []}

    # Step 2: If no TOC found, build one by analyzing all pages
    if not toc_data.get("toc_entries"):
        all_pages_summary = "\n".join(
            [f"Page {p['page']}: {p['text'][:300]}..." for p in pages]
        )
        structure_prompt = f"""Analyze this document and create a hierarchical structure (like a Table of Contents).
Identify main sections, subsections, and their page ranges.

Document page summaries:
{all_pages_summary}

Respond with a JSON list of sections:
[
    {{
        "title": "Section title",
        "level": 1,
        "start_page": 1,
        "end_page": 5
    }},
    ...
]

Only respond with valid JSON array, no other text."""

        structure_response = _call_llm(structure_prompt, model)
        try:
            cleaned = structure_response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()
            toc_entries = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: create a simple structure
            toc_entries = [{"title": "Document", "level": 1, "start_page": 1, "end_page": len(pages)}]
    else:
        toc_entries = toc_data["toc_entries"]

    # Step 3: Assign end pages if missing
    for i, entry in enumerate(toc_entries):
        if "end_page" not in entry:
            if i + 1 < len(toc_entries):
                entry["end_page"] = toc_entries[i + 1].get("start_page", len(pages)) - 1
            else:
                entry["end_page"] = len(pages)
        entry["end_page"] = max(entry["end_page"], entry.get("start_page", 1))

    # Step 4: Build hierarchical tree with summaries
    tree = _build_tree_recursive(toc_entries, pages, model, config)

    # Step 5: Add document-level description
    doc_description = ""
    if config.get("if_add_doc_description") == "yes":
        first_page_text = pages[0]["text"][:2000] if pages else ""
        desc_prompt = f"""Based on this document's first page, provide a brief 2-3 sentence description of what this document is about.

First page:
{first_page_text}

Respond with only the description text, nothing else."""

        doc_description = _call_llm(desc_prompt, model)

    return {
        "title": _infer_doc_title(pages, model),
        "description": doc_description,
        "total_pages": len(pages),
        "nodes": tree,
    }


def _infer_doc_title(pages: list[dict], model: str) -> str:
    """Infer document title from first page."""
    if not pages:
        return "Unknown Document"
    first_page = pages[0]["text"][:1000]
    prompt = f"""What is the title of this document? Based on the first page:

{first_page}

Respond with only the document title, nothing else."""
    return _call_llm(prompt, model).strip().strip('"')


def _build_tree_recursive(
    toc_entries: list[dict],
    pages: list[dict],
    model: str,
    config: dict,
    node_counter: list = None,
    level: int = 1,
) -> list[dict]:
    """
    Recursively build tree nodes from TOC entries.
    Groups entries by level to create parent-child hierarchy.
    """
    if node_counter is None:
        node_counter = [0]

    # Group entries by level
    current_level_entries = [e for e in toc_entries if e.get("level", 1) == level]
    child_entries = [e for e in toc_entries if e.get("level", 1) > level]

    if not current_level_entries:
        # If no entries at this level, try next level
        if child_entries:
            return _build_tree_recursive(child_entries, pages, model, config, node_counter, level + 1)
        return []

    nodes = []
    for i, entry in enumerate(current_level_entries):
        node_id = f"{node_counter[0]:04d}"
        node_counter[0] += 1

        start_page = entry.get("start_page", 1)
        end_page = entry.get("end_page", start_page)

        # Get page content for this node
        node_pages = [p for p in pages if start_page <= p["page"] <= end_page]
        node_text = "\n\n".join([p["text"] for p in node_pages])

        # Generate summary if configured
        summary = ""
        if config.get("if_add_node_summary") == "yes" and node_text:
            truncated_text = node_text[:4000]
            summary_prompt = f"""Summarize this section titled "{entry.get('title', 'Untitled')}" in 2-3 sentences:

{truncated_text}

Respond with only the summary, nothing else."""
            summary = _call_llm(summary_prompt, model)

        # Find child entries that belong to this node's page range
        children_entries = [
            e for e in child_entries
            if start_page <= e.get("start_page", 0) <= end_page
        ]

        child_nodes = []
        if children_entries:
            child_nodes = _build_tree_recursive(
                children_entries, pages, model, config, node_counter, level + 1
            )

        node = {
            "title": entry.get("title", "Untitled"),
            "node_id": node_id if config.get("if_add_node_id") == "yes" else None,
            "start_page": start_page,
            "end_page": end_page,
            "summary": summary,
        }

        if config.get("if_add_node_text") == "yes":
            node["text"] = node_text[:config.get("max_token_num_each_node", 20000)]

        if child_nodes:
            node["children"] = child_nodes

        nodes.append(node)

    return nodes


# ─── Main Index Function ────────────────────────────────────────────────────

def index_document(pdf_path: str, config_path: str = "config.yaml") -> dict:
    """
    Full indexing pipeline:
    1. Extract pages from PDF
    2. Build hierarchical tree index
    3. Save pages and tree to disk
    Returns the tree structure dict.
    """
    config = load_config(config_path)
    doc_name = os.path.splitext(os.path.basename(pdf_path))[0]

    print(f"[*] Extracting pages from: {pdf_path}")
    pages = extract_pages_from_pdf(pdf_path)
    print(f"   Found {len(pages)} pages")

    # Save extracted pages
    pages_dir = os.path.join("data", "pages")
    pages_path = save_pages(pages, pages_dir, doc_name)
    print(f"   Pages saved to: {pages_path}")

    print(f"[*] Building PageIndex tree structure...")
    tree = _build_toc_from_pages(pages, config)
    print(f"   Tree built with {_count_nodes(tree.get('nodes', []))} nodes")

    # Save tree structure
    trees_dir = os.path.join("data", "trees")
    os.makedirs(trees_dir, exist_ok=True)
    tree_path = os.path.join(trees_dir, f"{doc_name}_tree.json")
    with open(tree_path, "w", encoding="utf-8") as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)
    print(f"   Tree saved to: {tree_path}")

    return tree


def _count_nodes(nodes: list) -> int:
    """Count total nodes in tree recursively."""
    count = len(nodes)
    for node in nodes:
        if "children" in node:
            count += _count_nodes(node["children"])
    return count


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        index_document(sys.argv[1])
    else:
        print("Usage: python indexer.py <path_to_pdf>")
