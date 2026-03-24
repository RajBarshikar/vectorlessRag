"""
Reasoning-Based Tree Search Retriever.

Navigates the PageIndex hierarchical tree using LLM reasoning to find
the most relevant document sections for a given query. No vector similarity
search — pure reasoning-based retrieval.
"""

import os
import json
import litellm
from dotenv import load_dotenv

load_dotenv()


def _call_llm(prompt: str, model: str = "gpt-4o-2024-11-20", system_prompt: str = None) -> str:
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


# ─── Tree Loading ────────────────────────────────────────────────────────────

def load_tree(doc_name: str) -> dict:
    """Load a pre-built tree index from disk."""
    tree_path = os.path.join("data", "trees", f"{doc_name}_tree.json")
    if not os.path.exists(tree_path):
        raise FileNotFoundError(f"Tree index not found: {tree_path}")
    with open(tree_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pages(doc_name: str) -> list[dict]:
    """Load extracted page texts from disk."""
    pages_path = os.path.join("data", "pages", f"{doc_name}_pages.json")
    if not os.path.exists(pages_path):
        raise FileNotFoundError(f"Pages not found: {pages_path}")
    with open(pages_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── Reasoning-Based Tree Search ────────────────────────────────────────────

def tree_search(query: str, tree: dict, pages: list[dict], model: str = "gpt-4o-2024-11-20") -> list[dict]:
    """
    Perform reasoning-based tree search to find relevant document sections.

    The LLM acts as a reasoning engine that navigates the tree hierarchy,
    selecting the most relevant branches at each level — like a human expert
    using a table of contents to find specific information.

    Returns list of matched sections with their page content.
    """
    nodes = tree.get("nodes", [])
    if not nodes:
        return []

    doc_title = tree.get("title", "Unknown Document")
    doc_description = tree.get("description", "")

    # Step 1: LLM reasons over top-level nodes to select relevant branches
    relevant_sections = _reason_over_nodes(
        query=query,
        nodes=nodes,
        doc_title=doc_title,
        doc_description=doc_description,
        model=model,
        depth=0,
    )

    # Step 2: Gather page content for the selected sections
    results = []
    for section in relevant_sections:
        start_page = section.get("start_page", 1)
        end_page = section.get("end_page", start_page)

        # Get the actual page texts
        section_pages = [p for p in pages if start_page <= p["page"] <= end_page]
        section_text = "\n\n".join([p["text"] for p in section_pages])

        results.append({
            "title": section.get("title", "Untitled"),
            "node_id": section.get("node_id"),
            "start_page": start_page,
            "end_page": end_page,
            "summary": section.get("summary", ""),
            "content": section_text,
            "relevance_reasoning": section.get("reasoning", ""),
        })

    return results


def _reason_over_nodes(
    query: str,
    nodes: list[dict],
    doc_title: str,
    doc_description: str,
    model: str,
    depth: int = 0,
    max_depth: int = 3,
) -> list[dict]:
    """
    Use LLM reasoning to select relevant nodes at the current tree level,
    then recurse into children of selected nodes for finer granularity.
    """
    if not nodes or depth > max_depth:
        return []

    # Format nodes for LLM reasoning
    nodes_description = _format_nodes_for_reasoning(nodes)

    system_prompt = """You are a document retrieval expert. Your task is to navigate a hierarchical document 
index to find sections most relevant to a given query. Think step by step about which sections 
are likely to contain the answer, considering both direct relevance and indirect context."""

    prompt = f"""Document: "{doc_title}"
{f'Description: {doc_description}' if doc_description else ''}

Query: "{query}"

Here are the sections at the current level of the document hierarchy:

{nodes_description}

Which sections are most likely to contain information relevant to the query?
Select 1-3 most relevant sections. For each selected section, explain your reasoning.

Respond with a JSON array:
[
    {{
        "node_id": "0001",
        "title": "Section title",
        "reasoning": "Why this section is relevant..."
    }}
]

Only respond with valid JSON array, no other text."""

    response = _call_llm(prompt, model, system_prompt)

    try:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
        selected = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: return all nodes at this level
        return nodes[:2]

    # Map selected IDs back to node data
    result_sections = []
    for sel in selected:
        sel_id = sel.get("node_id", "")
        sel_title = sel.get("title", "")
        reasoning = sel.get("reasoning", "")

        # Find matching node
        matched_node = None
        for node in nodes:
            if node.get("node_id") == sel_id or node.get("title") == sel_title:
                matched_node = node
                break

        if not matched_node:
            continue

        # If this node has children, recurse deeper for finer granularity
        if "children" in matched_node and matched_node["children"]:
            child_results = _reason_over_nodes(
                query=query,
                nodes=matched_node["children"],
                doc_title=doc_title,
                doc_description=doc_description,
                model=model,
                depth=depth + 1,
                max_depth=max_depth,
            )
            if child_results:
                for cr in child_results:
                    cr["reasoning"] = f"{reasoning} -> {cr.get('reasoning', '')}"
                result_sections.extend(child_results)
            else:
                # No relevant children, use this node
                matched_node_copy = {**matched_node, "reasoning": reasoning}
                matched_node_copy.pop("children", None)
                result_sections.append(matched_node_copy)
        else:
            matched_node_copy = {**matched_node, "reasoning": reasoning}
            result_sections.append(matched_node_copy)

    # Fallback: if nothing was selected, return first few nodes
    if not result_sections and nodes:
        result_sections = [
            {**nodes[0], "reasoning": "Fallback: first section selected as most likely relevant"}
        ]

    return result_sections


def _format_nodes_for_reasoning(nodes: list[dict]) -> str:
    """Format tree nodes into a readable description for LLM reasoning."""
    parts = []
    for node in nodes:
        node_id = node.get("node_id", "?")
        title = node.get("title", "Untitled")
        summary = node.get("summary", "No summary available")
        start = node.get("start_page", "?")
        end = node.get("end_page", "?")
        has_children = "children" in node and bool(node["children"])

        part = f"""  [{node_id}] "{title}" (pages {start}-{end})
    Summary: {summary}
    Has sub-sections: {"Yes" if has_children else "No"}"""
        parts.append(part)

    return "\n\n".join(parts)


# ─── Convenience Function ───────────────────────────────────────────────────

def retrieve(query: str, doc_name: str, model: str = "gpt-4o-2024-11-20") -> list[dict]:
    """
    High-level retrieval function.
    Loads tree + pages and performs reasoning-based tree search.
    """
    tree = load_tree(doc_name)
    pages = load_pages(doc_name)
    return tree_search(query, tree, pages, model)
