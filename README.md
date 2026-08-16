# Vector-Based Document Retrieval System with FAISS

A complete mini-project demonstrating how to build a semantic document retrieval system with:

- **Sentence Transformers** for generating text embeddings
- **FAISS** for efficient vector similarity search
- **NumPy** for vector handling
- A small, curated document corpus
- Natural-language query retrieval
- Distance inspection and top-k results
- A reusable Python script and Jupyter notebook

## Project objective

The goal is to transform a corpus of text documents into dense vector representations, index those vectors with FAISS, and retrieve semantically relevant documents for a natural-language query.

For example:

> **Query:** `How can I use AI in industry?`

The system should prioritize documents about industrial AI, predictive maintenance, and AI applications in organizations rather than relying only on exact keyword matching.

## Architecture

```text
Text corpus
    |
    v
SentenceTransformer
    |
    v
Document embeddings
    |
    v
FAISS IndexFlatL2
    |
    v
Query embedding
    |
    v
Top-k nearest documents
```

## Project structure

```text
vector_based_document_retrieval_faiss/
├── data/
│   ├── 01_ai_industry.txt
│   ├── 02_faiss_vector_search.txt
│   ├── ...
│   └── 12_ai_logistics.txt
├── notebooks/
│   └── vector_document_retrieval.ipynb
├── src/
│   └── retrieval_system.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Requirements

Recommended Python version: **3.10+**

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

If you are on macOS/Linux and prefer a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## ⚠️ Important: use the project virtual environment

This updated version avoids the common `torchao` and `torchvision::nms` dependency conflicts.

Create and activate the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Register the Jupyter kernel:

```bash
python -m ipykernel install --user --name vector-faiss --display-name "Python (Vector FAISS)"
```

Then select **Python (Vector FAISS)** in Jupyter.

For detailed troubleshooting, see `SETUP_TROUBLESHOOTING.md`.

## Run the Python script

From the project root:

```bash
python src/retrieval_system.py
```

The script:

1. Loads the text corpus.
2. Loads `all-MiniLM-L6-v2`.
3. Generates document embeddings.
4. Creates a FAISS `IndexFlatL2`.
5. Adds the embeddings to the index.
6. Encodes a natural-language query.
7. Retrieves the top 3 documents.
8. Prints the distance and retrieved content.

The first execution may download the sentence-transformers model.

## Run the notebook

Start Jupyter:

```bash
jupyter notebook
```

Then open:

```text
notebooks/vector_document_retrieval.ipynb
```

The notebook contains explanatory markdown, commented code, corpus preparation, embedding generation, FAISS indexing, query search, and result interpretation.

## Core implementation

The central FAISS workflow is:

```python
embeddings = model.encode(corpus, convert_to_numpy=True)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.asarray(embeddings, dtype=np.float32))

query_vector = model.encode(
    [query],
    convert_to_numpy=True
).astype(np.float32)

distances, indices = index.search(query_vector, k=3)
```

### Why `IndexFlatL2`?

`IndexFlatL2` performs exact nearest-neighbor search using squared Euclidean distance. It is simple and appropriate for demonstrating the basic FAISS indexing workflow.

For larger production-scale datasets, approximate indexes such as IVF or HNSW can be considered depending on latency, memory, accuracy, and update requirements.

## Expected behavior

For a query such as:

```text
How can I use AI in industry?
```

the retrieved documents should include content related to:

- Artificial Intelligence in industries
- Industrial predictive maintenance
- AI applications in logistics

The exact ranking can vary slightly depending on library versions and model behavior.

## Important implementation detail

FAISS expects numeric vectors with a compatible data type. This project explicitly converts embeddings to `float32` before indexing/searching:

```python
embeddings = embeddings.astype("float32")
query_vector = query_vector.astype("float32")
```

## Learning outcomes

After completing this project, you should understand:

- What an embedding is
- How semantic text representations work
- How to create embeddings with Sentence Transformers
- How FAISS indexes vectors
- How nearest-neighbor search works
- How to retrieve documents using a natural-language query
- Why vector retrieval is useful for semantic search and RAG systems

## Possible extensions

You can extend the project by:

1. Adding 100+ documents.
2. Reading PDFs instead of `.txt` files.
3. Splitting long documents into chunks.
4. Saving/loading the FAISS index with `faiss.write_index`.
5. Adding metadata such as filename, title, and source.
6. Comparing L2 distance with cosine similarity.
7. Building a Streamlit or FastAPI interface.
8. Connecting the retrieval step to an LLM for Retrieval-Augmented Generation (RAG).
9. Benchmarking different FAISS indexes.
10. Adding evaluation queries with expected relevant documents.

## References

- FAISS documentation: https://faiss.ai/
- Sentence Transformers documentation: https://www.sbert.net/
- Sentence Transformers on Hugging Face: https://huggingface.co/sentence-transformers
- NumPy documentation: https://numpy.org/doc/
