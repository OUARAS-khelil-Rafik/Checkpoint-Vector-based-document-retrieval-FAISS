"""
Vector-Based Document Retrieval System with FAISS

This script demonstrates the complete semantic retrieval workflow:
1. Load a small text corpus.
2. Generate embeddings with Sentence Transformers.
3. Build a FAISS vector index.
4. Embed a natural-language query.
5. Retrieve the nearest documents.
"""

from pathlib import Path

try:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
except Exception as exc:
    raise RuntimeError(
        "\nDependency import failed.\n"
        "Please create the project .venv and run: pip install -r requirements.txt\n"
        "See SETUP_TROUBLESHOOTING.md for the complete setup.\n\n"
        f"Original error: {exc}"
    ) from exc


# Resolve paths relative to the project root so the script works
# regardless of the directory from which it is launched.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Use a lightweight, widely used sentence embedding model.
MODEL_NAME = "all-MiniLM-L6-v2"

# Retrieve the three closest documents for each query.
TOP_K = 3


def load_corpus(data_dir: Path) -> tuple[list[str], list[str]]:
    """Load .txt documents and return filenames plus document text."""
    files = sorted(data_dir.glob("*.txt"))

    if not files:
        raise FileNotFoundError(f"No .txt documents found in {data_dir}")

    filenames = [file.name for file in files]
    corpus = [file.read_text(encoding="utf-8").strip() for file in files]

    return filenames, corpus


def build_index(model: SentenceTransformer, corpus: list[str]) -> faiss.IndexFlatL2:
    """Embed the corpus and build an exact FAISS L2 index."""
    # Sentence Transformers returns one dense vector per document.
    embeddings = model.encode(
        corpus,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    # FAISS works with float32 vectors.
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # The vector dimension is determined by the embedding model.
    dimension = embeddings.shape[1]

    # IndexFlatL2 performs exact nearest-neighbor search
    # using squared Euclidean (L2) distance.
    index = faiss.IndexFlatL2(dimension)

    # Add all document vectors to the FAISS index.
    index.add(embeddings)

    print(f"Embedding dimension: {dimension}")
    print(f"Indexed documents: {index.ntotal}")

    return index


def search(
    model: SentenceTransformer,
    index: faiss.IndexFlatL2,
    filenames: list[str],
    corpus: list[str],
    query: str,
    top_k: int = TOP_K,
) -> None:
    """Embed a query and print its nearest documents."""
    # Convert the natural-language query into the same vector space
    # used for the document embeddings.
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
    ).astype(np.float32)

    # FAISS returns:
    # D = distances between the query and retrieved vectors
    # I = integer positions of the retrieved documents
    distances, indices = index.search(query_vector, top_k)

    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    for rank, (distance, idx) in enumerate(
        zip(distances[0], indices[0]), start=1
    ):
        print(f"\n#{rank} | L2 distance: {distance:.4f}")
        print(f"File: {filenames[idx]}")
        print(f"Document: {corpus[idx]}")


def main() -> None:
    """Run the complete document retrieval demonstration."""
    print("Loading document corpus...")
    filenames, corpus = load_corpus(DATA_DIR)

    print(f"Loaded {len(corpus)} documents.")

    print(f"\nLoading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("\nBuilding FAISS index...")
    index = build_index(model, corpus)

    # Main assignment query.
    query = "How can I use AI in industry?"

    search(
        model=model,
        index=index,
        filenames=filenames,
        corpus=corpus,
        query=query,
        top_k=TOP_K,
    )


if __name__ == "__main__":
    main()
