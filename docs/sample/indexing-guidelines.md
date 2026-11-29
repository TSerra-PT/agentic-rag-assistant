# Indexing guidelines

## Chunks

The indexing guidelines recommend a chunk overlap of 120 characters. Target a chunk size of 800 characters. Split Markdown on headings before applying the size window.

## Embeddings

Compare embeddings with cosine similarity. Re-embed a document when its checksum changes. Skip pages that contain only repeated boilerplate.
