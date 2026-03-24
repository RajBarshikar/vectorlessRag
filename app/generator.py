"""
Answer Generator — Produces grounded answers from retrieved context.

Takes the retrieved document sections and user query, constructs a
context-aware prompt, and generates an answer with page references.
"""

import os
import litellm
from dotenv import load_dotenv

load_dotenv()


def generate_answer(
    query: str,
    retrieved_sections: list[dict],
    model: str = "gpt-4o-2024-11-20",
    doc_title: str = "",
) -> dict:
    """
    Generate a grounded answer using retrieved document context.

    Args:
        query: User's question
        retrieved_sections: List of sections from the retriever
        model: LLM model to use
        doc_title: Title of the source document

    Returns:
        Dict with answer, references, and reasoning trace
    """
    if not retrieved_sections:
        return {
            "answer": "I couldn't find relevant information in the document to answer your question.",
            "references": [],
            "reasoning_trace": "No relevant sections were retrieved.",
        }

    # Build context from retrieved sections
    context_parts = []
    references = []

    for i, section in enumerate(retrieved_sections):
        title = section.get("title", "Untitled")
        content = section.get("content", "")
        start_page = section.get("start_page", "?")
        end_page = section.get("end_page", "?")
        reasoning = section.get("relevance_reasoning", "")

        # Truncate very long sections to stay within token limits
        max_content_length = 6000
        if len(content) > max_content_length:
            content = content[:max_content_length] + "\n... [truncated]"

        context_parts.append(
            f"--- Section {i+1}: \"{title}\" (Pages {start_page}-{end_page}) ---\n{content}"
        )

        references.append({
            "section": title,
            "pages": f"{start_page}-{end_page}",
            "node_id": section.get("node_id"),
            "retrieval_reasoning": reasoning,
        })

    context = "\n\n".join(context_parts)

    system_prompt = """You are a precise document question-answering assistant. 
Your answers must be grounded in the provided document context only. 
Always cite specific page numbers when making claims.
If the context doesn't contain enough information to fully answer the question, say so explicitly.
Be thorough but concise."""

    prompt = f"""Based on the following sections from the document "{doc_title}", please answer the question.

DOCUMENT CONTEXT:
{context}

QUESTION: {query}

Please provide a comprehensive answer based ONLY on the document context above. 
Include specific page references (e.g., "As described on page X...") to support your answer.
If the provided context doesn't contain sufficient information, clearly state what's missing."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    response = litellm.completion(
        model=model,
        messages=messages,
        api_key=os.getenv("CHATGPT_API_KEY"),
        temperature=0.1,
    )

    answer = response.choices[0].message.content

    # Build reasoning trace
    reasoning_trace = "Retrieval path:\n"
    for ref in references:
        reasoning_trace += f"  -> {ref['section']} (Pages {ref['pages']}): {ref['retrieval_reasoning']}\n"

    return {
        "answer": answer,
        "references": references,
        "reasoning_trace": reasoning_trace,
    }
