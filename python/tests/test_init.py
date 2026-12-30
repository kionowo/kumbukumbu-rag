"""Test kumbukumbu_rag package initialization."""

import kumbukumbu_rag


def test_version():
    """Test that version is available."""
    assert hasattr(kumbukumbu_rag, "__version__")
    assert isinstance(kumbukumbu_rag.__version__, str)
    assert len(kumbukumbu_rag.__version__) > 0


def test_rust_version():
    """Test that Rust version is available or None."""
    assert hasattr(kumbukumbu_rag, "__rust_version__")
    if kumbukumbu_rag.__rust_version__ is not None:
        assert isinstance(kumbukumbu_rag.__rust_version__, str)
