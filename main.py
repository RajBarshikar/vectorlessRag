"""
Vectorless RAG — Main Entry Point

CLI for indexing documents, querying, and starting the web server.
Uses PageIndex Technology for reasoning-based retrieval.
"""

import argparse
import sys
from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Vectorless RAG — Reasoning-based RAG powered by PageIndex",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py index --pdf documents/paper.pdf     Index a PDF document
  python main.py query --question "What is...?"      Query indexed document
  python main.py serve                                Start web server
  python main.py list                                 List indexed documents
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Index command
    index_parser = subparsers.add_parser("index", help="Index a PDF document")
    index_parser.add_argument("--pdf", required=True, help="Path to PDF file")

    # Query command
    query_parser = subparsers.add_parser("query", help="Query an indexed document")
    query_parser.add_argument("--question", "-q", required=True, help="Question to ask")
    query_parser.add_argument("--doc", "-d", help="Document name (default: first available)")

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start web server")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Host (default: 0.0.0.0)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")

    # List command
    subparsers.add_parser("list", help="List indexed documents")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "index":
        from app.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline()
        tree = pipeline.index(args.pdf)
        print(f"\n[OK] Document indexed successfully!")
        print(f"   Title: {tree.get('title', 'Unknown')}")
        print(f"   Pages: {tree.get('total_pages', 0)}")

    elif args.command == "query":
        from app.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline()
        result = pipeline.query(args.question, args.doc)
        print(f"\n{'='*60}")
        print(f"Answer:\n")
        print(result["answer"])
        print(f"\n{'='*60}")
        print(f"References:")
        for ref in result["references"]:
            print(f"   - {ref['section']} (Pages {ref['pages']})")
        print(f"\nReasoning Trace:")
        print(result["reasoning_trace"])

    elif args.command == "serve":
        import uvicorn
        print(f"\n[*] Starting Vectorless RAG server at http://{args.host}:{args.port}")
        print(f"    Open http://localhost:{args.port} in your browser\n")
        uvicorn.run("server:app", host=args.host, port=args.port, reload=True)

    elif args.command == "list":
        from app.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline()
        docs = pipeline.list_documents()
        if not docs:
            print("No documents indexed yet.")
        else:
            print(f"\nIndexed Documents ({len(docs)}):")
            for doc in docs:
                print(f"   - {doc}")


if __name__ == "__main__":
    main()
