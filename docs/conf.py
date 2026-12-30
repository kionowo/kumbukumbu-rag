# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/config

import os
import sys
from pathlib import Path
from datetime import datetime

# Add the Python source directory to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "python" / "src"))

# Project information
project = "Kumbukumbu RAG"
copyright = f"{datetime.now().year}, Kumbukumbu Contributors"
author = "Kumbukumbu Contributors"

try:
    import kumbukumbu_rag
    release = kumbukumbu_rag.__version__
except ImportError:
    release = "0.1.0"

version = ".".join(release.split(".")[:2])

# General configuration
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosectionlabel",
    "sphinx_rtd_theme",
    "sphinx.ext.githubpages",
]

# Napoleon configuration for Google/NumPy style docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "Sequence": ":py:class:`collections.abc.Sequence`",
    "Iterable": ":py:class:`collections.abc.Iterable`",
    "Dict": ":py:class:`dict`",
    "List": ":py:class:`list`",
    "Tuple": ":py:class:`tuple`",
    "Set": ":py:class:`set`",
    "Optional": ":py:obj:`typing.Optional`",
}

# Autodoc configuration
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "special-members": "__init__",
    "undoc-members": True,
    "show-inheritance": True,
}

autodoc_typehints = "description"
autodoc_typehints_description_target = "all"

# Autosummary configuration
autosummary_generate = True
autosummary_generate_overwrite = True

# Intersphinx configuration
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/reference/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "pydantic": ("https://docs.pydantic.dev/latest/", None),
}

# Autodoc skip patterns
def autodoc_skip_member(app, what, name, obj, skip, options):
    """Skip certain members from autodoc."""
    if name.startswith("_"):
        return True
    return skip

def setup(app):
    app.connect("autodoc-skip-member", autodoc_skip_member)

# HTML output configuration
html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "logo_only": False,
    "prev_next_buttons_location": "bottom",
    "style_external_links": False,
    "vcs_pageview_mode": "blob",
    "style_nav_header_background": "#2980B9",
    "collapse_navigation": True,
    "sticky_navigation": True,
    "navigation_depth": 4,
    "includehidden": True,
    "titles_only": False,
}

html_static_path: list[str] = []
html_css_files: list[str] = []
html_logo = None
html_favicon = None

# Sidebar configuration
html_sidebars = {
    "**": ["globaltoc.html", "relations.html", "sourcelink.html", "searchbox.html"]
}

# Source configuration
source_suffix = {
    ".rst": None,
}

master_doc = "index"

# Exclude patterns
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "*.pyc",
    "*.pyo",
    "*.egg-info",
    ".git",
    ".github",
    "venv",
    "env",
    ".pytest_cache",
    ".mypy_cache",
]

# RST configuration
rst_prolog = """
.. role:: python(code)
   :language: python
.. role:: rust(code)
   :language: rust
"""

# Highlighting
pygments_style = "sphinx"
highlight_language = "python"

# LaTeX configuration (for PDF generation)
latex_elements = {
    "papersize": "letterpaper",
    "pointsize": "10pt",
    "preamble": r"""
\usepackage{amsmath}
\usepackage{amssymb}
""",
}

latex_documents = [
    ("index", "KumbukumbuRAG.tex", "Kumbukumbu RAG Documentation",
     "Kumbukumbu Contributors", "manual"),
]

# Man page configuration
man_pages = [
    ("index", "kumbukumbu-rag", "Kumbukumbu RAG Documentation",
     ["Kumbukumbu Contributors"], 1)
]

# Texinfo configuration
texinfo_documents = [
    ("index", "KumbukumbuRAG", "Kumbukumbu RAG Documentation",
     "Kumbukumbu Contributors", "KumbukumbuRAG",
     "High-performance RAG system with Rust core and Python bindings.",
     "Miscellaneous"),
]

# Linkcheck configuration
linkcheck_ignore = [
    r"https://github\.com/[^/]+/[^/]+/edit/.*",
    r"https://github\.com/[^/]+/[^/]+/blob/.*",
]

# Options for htmlhelp output
htmlhelp_basename = "KumbukumbuRAGdoc"

# Doctest configuration
doctest_default_flags = (
    """
    +ELLIPSIS
    +IGNORE_EXCEPTION_DETAIL
    +NORMALIZE_WHITESPACE
    """
)

# Enable nitpicky mode
nitpick_ignore = []

# Suppress warnings
suppress_warnings = ["ref.python"]

# Logging configuration
import logging
logging.basicConfig(level=logging.WARNING)

# Attributes in a docstring, not a second description of each field.
napoleon_use_ivar = True
