"""Verify that the project environment has the required dependencies."""

import sys

print("Python:", sys.version)
print("Executable:", sys.executable)

import numpy
import torch
import torchvision
import faiss
import transformers
import sentence_transformers

print("NumPy:", numpy.__version__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("FAISS:", faiss.__version__)
print("Transformers:", transformers.__version__)
print("Sentence Transformers:", sentence_transformers.__version__)

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model: all-MiniLM-L6-v2")
print("Embedding dimension:", model.get_sentence_embedding_dimension())
print("\nEnvironment verification: SUCCESS")
