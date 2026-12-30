# What this image carries besides Kumbukumbu RAG

| Component | Licence | Source |
|---|---|---|
| ONNX Runtime | MIT, see `onnxruntime/` beside this file | <https://github.com/microsoft/onnxruntime> |
| Embedding model `paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | <https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2> |
| Reranking model `ms-marco-MiniLM-L6-v2`, in its ONNX conversion by Xenova | Apache-2.0 (the original model) | <https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2>, <https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2> |
| Python and Debian, from the `python` image | see `/usr/share/doc/*/copyright` | <https://hub.docker.com/_/python> |

The models are the files their authors publish, unchanged. The Python packages
carry their licences in their `.dist-info` directories.
