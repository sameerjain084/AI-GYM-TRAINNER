from pathlib import Path
import chromadb

from services.rag.build_index import build_index

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "gym_knowledge"


def _get_collection():
    """Collection return karta hai; agar DB/collection missing ho toh auto-build karta hai."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception:
        # Streamlit Cloud par chroma_db gitignored hai, isliye pehli baar auto-build hoga
        build_index()
        return client.get_collection(name=COLLECTION_NAME)


def retrieve_context(query: str, top_k: int = 3) -> list[dict]:
    """User query ke basis par ChromaDB se top_k relevant chunks nikalta hai."""
    collection = _get_collection()

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    chunks = []
    for doc, meta, dist in zip(docs, metas, distances):
        chunks.append({
            "text": doc,
            "source": meta.get("source", ""),
            "topic": meta.get("topic", ""),
            "distance": round(dist, 4),
        })

    return chunks


if __name__ == "__main__":
    test_query = "squats mein knees andar ja rahi hai kya fix hai?"
    matches = retrieve_context(test_query, top_k=2)

    print(f"Query: {test_query}\n")
    for i, m in enumerate(matches, 1):
        print(f"--- Match {i} | Source: {m['source']} | Topic: {m['topic']} | Distance: {m['distance']} ---")
        print(m["text"])
        print()