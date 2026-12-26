from pathlib import Path
import chromadb

# Paths set kar rahe hain
BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowledge_base"
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "gym_knowledge"


def chunk_markdown(file_path: Path) -> list[dict]:
    """Ek markdown file ko '##' headings ke basis par chhote chunks mein todta hai."""
    text = file_path.read_text(encoding="utf-8")
    sections = text.split("\n## ")
    chunks = []

    for i, section in enumerate(sections):
        # Pehla section file ka main title (# ...) hota hai, use skip kar rahe hain
        if i == 0 and section.startswith("# ") and "\n## " not in section:
            continue

        content = f"## {section.strip()}" if i > 0 else section.strip()
        heading = content.splitlines()[0].replace("##", "").strip()

        chunks.append({
            "id": f"{file_path.stem}_{i}",
            "text": content,
            "metadata": {
                "source": file_path.name,
                "topic": heading,
            },
        })

    return chunks


def build_index():
    """Saari .md files padh kar ChromaDB mein store karta hai."""
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Agar purana index hai toh delete karke fresh bana rahe hain (duplicates se bachne ke liye)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    all_chunks = []
    for md_file in sorted(KB_DIR.glob("*.md")):
        file_chunks = chunk_markdown(md_file)
        all_chunks.extend(file_chunks)
        print(f"Loaded {len(file_chunks)} chunks from {md_file.name}")

    if not all_chunks:
        print("No chunks found! Check knowledge_base folder.")
        return

    collection.add(
        ids=[c["id"] for c in all_chunks],
        documents=[c["text"] for c in all_chunks],
        metadatas=[c["metadata"] for c in all_chunks],
    )

    print(f"\nDone! Total {len(all_chunks)} chunks saved to {DB_DIR}")


if __name__ == "__main__":
    build_index()