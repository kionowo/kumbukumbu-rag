# Python bindings

The PyO3 extension of the [`kumbukumbu-rag`](https://github.com/kionowo/kumbukumbu-rag) Python package. It is not
installed on its own: `pip install -e .` at the root of the repository builds it
with maturin and puts it in the package. Its tests are in `tests/`, run from the
root by `pytest rust/python/tests`.
