# Environment Setup & Troubleshooting

## Why this project uses pinned versions

The original environment had incompatible ML packages:

- `torch 2.13.0`
- `torchao 0.18.0`
- `transformers 5.15.0`
- an incompatible `torchvision`

This caused errors such as:

```text
ModuleNotFoundError: No module named 'torch._inductor.kernel.flex_attention'
```

and:

```text
RuntimeError: operator torchvision::nms does not exist
```

For this project, `torchao` is **not required**.

The updated project uses a clean virtual environment and a matched PyTorch/torchvision pair.

## Recommended installation on macOS

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Verify the environment:

```bash
python -c "import torch; import torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__)"
```

Then verify Sentence Transformers:

```bash
python -c "from sentence_transformers import SentenceTransformer; print('Sentence Transformers: OK')"
```

Then verify FAISS:

```bash
python -c "import faiss; print('FAISS:', faiss.__version__)"
```

## Jupyter kernel

Install/register the project kernel:

```bash
python -m ipykernel install --user   --name vector-faiss   --display-name "Python (Vector FAISS)"
```

Open Jupyter:

```bash
jupyter notebook
```

Select:

```text
Kernel → Change Kernel → Python (Vector FAISS)
```

Inside the notebook, verify:

```python
import sys
print(sys.executable)
```

It should point to:

```text
.../vector_based_document_retrieval_faiss/.venv/bin/python
```

## Important

Do not install `torchao` for this assignment.

If your old global environment contains `torchao`, that does not matter once the notebook uses the new `.venv` kernel.

## Run the project

```bash
python src/retrieval_system.py
```

The first run downloads the `all-MiniLM-L6-v2` embedding model.

## References

- PyTorch version compatibility: https://pytorch.org/get-started/previous-versions/
- Sentence Transformers: https://www.sbert.net/
- FAISS: https://faiss.ai/
