"""
Path configuration for the RAG system: path templates, constants, and directory helpers.
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Union

from .runtime_config import EMBEDDING_MODEL  # noqa: F401 - re-exported for convenience


def get_default_rag_path():
    """Resolve a default RAG data path (development fallback only).

    Resolution order:

    1. If the current working directory looks like an app directory
       (it contains ``config/config.yaml``), use ``<cwd>/data/rag``.
    2. Otherwise fall back to ``/data/rag`` — matching the
       ``KUMBUKUMBU_DATA_DIR=/data`` environment variable already set in
       ``docker-compose.yml``.

    .. important::
        In production, ``RAG_DATA_PATH`` MUST be set explicitly. This
        function is only a *development* fallback; the previous behaviour
        traversed five parent directories from the installed package, which
        is fragile in production containers where the package lives under
        ``site-packages``. When neither ``RAG_DATA_PATH`` nor a
        ``config/config.yaml`` marker is found, a warning is emitted so
        operators are alerted to the missing configuration.
    """
    # Check if we're in an app directory (has config/config.yaml)
    cwd = Path.cwd()
    if (cwd / "config" / "config.yaml").exists():
        # We're in an app directory, use app-specific data
        return str(cwd / "data" / "rag")

    # No app marker and no RAG_DATA_PATH override: use a well-defined
    # default rather than walking parent directories. Warn (don't fail) so
    # operators notice the configuration is missing.
    _logger.warning(
        "RAG_DATA_PATH is not set and no 'config/config.yaml' app marker was "
        "found; falling back to '/data/rag'. Set RAG_DATA_PATH explicitly in "
        "production."
    )
    return "/data/rag"


def get_rag_data_path() -> str:
    """Resolve the RAG data path lazily, at use-time.

    Reads the ``RAG_DATA_PATH`` environment variable on every call and
    falls back to :func:`get_default_rag_path` when it is unset. Kept a
    function (not a module-level constant) so path resolution is not
    frozen at import time and has no import-time side-effects.
    """
    return os.environ.get("RAG_DATA_PATH", get_default_rag_path())


# Legacy paths for backward compatibility (will be deprecated)
LEGACY_RAG_DATA_PATH = os.path.join(os.path.dirname(__file__), "data")
LEGACY_NEW_DOCUMENTS_PATH = os.path.join(LEGACY_RAG_DATA_PATH, "new_documents")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SEARCH_K = 8
RERANK_K = 5
USE_RERANKING = True

# Configuration par défaut des domaines
DEFAULT_DOMAINS = ["framework"]

# Paramètres spécifiques par domaine (optionnel)
DOMAIN_CONFIG: Dict[str, Dict[str, Union[int, float, bool, str]]] = {"framework": {"CHUNK_SIZE": 500, "RERANK_K": 5}}


def get_domain_config(domain: str) -> Dict[str, Union[int, float, bool, str]]:
    """
    Obtenir la configuration pour un domaine spécifique.

    Args:
        domain: Nom du domaine

    Returns:
        Configuration du domaine
    """
    if domain in DOMAIN_CONFIG:
        return DOMAIN_CONFIG[domain]
    return {
        "CHUNK_SIZE": CHUNK_SIZE,
        "CHUNK_OVERLAP": CHUNK_OVERLAP,
        "SEARCH_K": SEARCH_K,
        "RERANK_K": RERANK_K,
        "USE_RERANKING": USE_RERANKING,
    }


def get_vectorstore_path(domain: str) -> str:
    """
    Obtenir le chemin vers la base vectorielle pour un domaine spécifique.

    Args:
        domain: Nom du domaine

    Returns:
        Chemin vers la base vectorielle
    """
    return os.path.join(get_rag_data_path(), f"vectorstore_{domain}")


def get_new_documents_path(domain: str) -> str:
    """
    Obtenir le chemin vers les nouveaux documents pour un domaine spécifique.

    Args:
        domain: Nom du domaine

    Returns:
        Chemin vers les nouveaux documents
    """
    return os.path.join(get_rag_data_path(), "documents", domain)


def ensure_rag_directories():
    """
    Créer les répertoires RAG s'ils n'existent pas.

    Returns:
        True si les répertoires ont été créés avec succès
    """
    try:
        # Create main RAG directory
        rag_path = Path(get_rag_data_path())
        rag_path.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        (rag_path / "documents").mkdir(exist_ok=True)
        (rag_path / "processed").mkdir(exist_ok=True)
        (rag_path / "vectorstore").mkdir(exist_ok=True)
        (rag_path / "cache").mkdir(exist_ok=True)

        return True
    except Exception as e:
        print(f"Erreur lors de la création des répertoires RAG: {e}")
        return False


def get_documents_path() -> str:
    """
    Obtenir le chemin principal vers les documents RAG.

    Directory creation is intentionally *not* performed here — call
    :func:`ensure_rag_directories` once as an explicit setup step. This
    getter has no filesystem side-effects.

    Returns:
        Chemin vers le répertoire des documents
    """
    return os.path.join(get_rag_data_path(), "documents")


def find_documents_in_legacy_paths() -> List[str]:
    """
    Chercher des documents dans les anciens emplacements pour migration.

    Returns:
        Liste des chemins vers les documents trouvés
    """
    import glob

    legacy_paths = [
        LEGACY_NEW_DOCUMENTS_PATH,
    ]
    # Allow additional legacy paths via environment variable (comma-separated)
    extra_legacy = os.environ.get("RAG_LEGACY_PATHS")
    if extra_legacy:
        legacy_paths.extend([p.strip() for p in extra_legacy.split(",") if p.strip()])

    found_docs = []
    for legacy_path in legacy_paths:
        if os.path.exists(legacy_path):
            # Find all supported document types
            for ext in ["*.pdf", "*.txt", "*.md", "*.docx"]:
                found_docs.extend(glob.glob(os.path.join(legacy_path, ext)))

    return found_docs


# ─────────────────────────────────────────────────────────────────────────
# Domain-folder initialization
# ─────────────────────────────────────────────────────────────────────────
# Inlined from the former rag/init_domain_folders.py module — small
# pair of functions that initialize on-disk folder layout for a domain
# (vectorstore + new_documents + processed_documents + a README seed).
#
# Lives here because the only configuration these functions consume is
# RAG_DATA_PATH (this module's canonical path constant). Splitting them
# out as their own module created an indirection through `from .config
# import RAG_DATA_PATH as RAG_DATA_DIR` for what is two short helpers.

_logger = logging.getLogger(__name__)


def init_domain_folders(domain: str, force: bool = False) -> bool:
    """Initialise the on-disk folder layout for a single RAG domain.

    Creates ``vectorstore_<domain>/``, ``new_documents/<domain>/``, and
    ``processed_documents/<domain>/`` under :data:`RAG_DATA_PATH`,
    plus a README inside the new-documents directory describing
    supported file formats.

    Args:
        domain: domain name (lowercased internally).
        force: when True, existing directories are wiped and recreated.

    Returns:
        True when folders were created (or recreated under ``force``);
        False when they already existed and ``force=False``.
    """
    domain = domain.lower()

    rag_data_path = get_rag_data_path()
    vectorstore_dir = os.path.join(rag_data_path, f"vectorstore_{domain}")
    new_docs_dir = os.path.join(rag_data_path, "new_documents", domain)
    processed_docs_dir = os.path.join(rag_data_path, "processed_documents", domain)

    dirs_exist = any(os.path.exists(d) for d in [vectorstore_dir, new_docs_dir, processed_docs_dir])

    if dirs_exist and not force:
        _logger.warning(
            "Folders for domain '%s' already exist. Pass force=True to recreate.",
            domain,
        )
        return False

    if dirs_exist and force:
        for d in (vectorstore_dir, new_docs_dir, processed_docs_dir):
            if os.path.exists(d):
                shutil.rmtree(d)
                _logger.info("Removed: %s", d)

    for d in (vectorstore_dir, new_docs_dir, processed_docs_dir):
        os.makedirs(d, exist_ok=True)

    _logger.info("Initialised folders for domain '%s'", domain)

    readme_path = os.path.join(new_docs_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(
            f"# Documents for domain `{domain}`\n\n"
            f"Place documents (PDF / DOCX / TXT / MD) in this directory, then\n"
            f"run the processing pipeline to ingest them. Processed documents\n"
            f"are moved to `processed_documents/{domain}/`.\n"
        )
    return True


def init_all_domains(domains: List[str], force: bool = False) -> None:
    """Initialise the on-disk folder layout for every domain in *domains*.

    Ensures the parent ``new_documents/`` and ``processed_documents/``
    directories exist, then delegates to :func:`init_domain_folders`
    for each domain.
    """
    rag_data_path = get_rag_data_path()
    os.makedirs(rag_data_path, exist_ok=True)
    os.makedirs(os.path.join(rag_data_path, "new_documents"), exist_ok=True)
    os.makedirs(os.path.join(rag_data_path, "processed_documents"), exist_ok=True)
    for domain in domains:
        init_domain_folders(domain, force=force)
    _logger.info("Initialised folders for: %s", ", ".join(domains))
