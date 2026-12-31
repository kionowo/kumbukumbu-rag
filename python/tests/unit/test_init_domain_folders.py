"""Unit tests for rag/init_domain_folders.py module."""

from unittest.mock import patch

import pytest

from kumbukumbu_rag.rag.path_config import (
    get_new_documents_path,
    get_rag_data_path,
    get_vectorstore_path,
    init_all_domains,
    init_domain_folders,
)


class TestInitDomainFolders:
    def test_creates_directories(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            result = init_domain_folders("test_domain")
            assert result is True
            assert (tmp_path / "vectorstore_test_domain").exists()
            assert (tmp_path / "new_documents" / "test_domain").exists()
            assert (tmp_path / "processed_documents" / "test_domain").exists()

    def test_creates_readme(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            init_domain_folders("mydom")
            readme = tmp_path / "new_documents" / "mydom" / "README.md"
            assert readme.exists()
            content = readme.read_text(encoding="utf-8")
            assert "mydom" in content

    def test_normalizes_domain_name(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            init_domain_folders("MyDomain")
            assert (tmp_path / "vectorstore_mydomain").exists()

    def test_existing_without_force(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            init_domain_folders("test")
            result = init_domain_folders("test", force=False)
            assert result is False

    def test_existing_with_force(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            init_domain_folders("test")
            # Write a file to verify it gets removed
            (tmp_path / "vectorstore_test" / "data.bin").write_text("old data", encoding="utf-8")
            result = init_domain_folders("test", force=True)
            assert result is True
            assert not (tmp_path / "vectorstore_test" / "data.bin").exists()


class TestInitAllDomains:
    def test_creates_base_dirs(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            init_all_domains(["legal", "finance"])
            assert (tmp_path / "new_documents").exists()
            assert (tmp_path / "processed_documents").exists()
            assert (tmp_path / "vectorstore_legal").exists()
            assert (tmp_path / "vectorstore_finance").exists()

    def test_empty_domains(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            init_all_domains([])
            assert (tmp_path / "new_documents").exists()

    def test_with_force(self, tmp_path):
        with patch("kumbukumbu_rag.rag.path_config.get_rag_data_path", return_value=str(tmp_path)):
            init_all_domains(["test"], force=False)
            init_all_domains(["test"], force=True)
            assert (tmp_path / "vectorstore_test").exists()


class TestDomainNames:
    @pytest.mark.parametrize("domain", ["..", ".", "", "  ", "../other", "a/b", "a\\b", "/", "C:", "{outside}"])
    def test_a_domain_is_a_folder_name_and_nothing_else(self, domain, tmp_path, monkeypatch):
        """``force`` deletes the folders of a domain: ``..`` was the data directory
        itself, and an absolute path any directory at all."""
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "precious").write_text("x", encoding="utf-8")
        data = tmp_path / "rag"
        monkeypatch.setenv("RAG_DATA_PATH", str(data))
        init_domain_folders("legal")
        domain = domain.format(outside=outside)
        for call in (get_vectorstore_path, get_new_documents_path, lambda d: init_domain_folders(d, force=True)):
            with pytest.raises(ValueError, match="domain"):
                call(domain)
        assert (outside / "precious").exists()
        assert (data / "new_documents" / "legal" / "README.md").exists()

    def test_documents_are_looked_for_where_they_are_put(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAG_DATA_PATH", str(tmp_path))
        init_domain_folders("Legal")
        for path in (get_new_documents_path("Legal"), get_vectorstore_path("Legal")):
            assert (tmp_path / path).is_dir()

    def test_no_warning_when_the_path_is_set(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv("RAG_DATA_PATH", str(tmp_path))
        assert get_rag_data_path() == str(tmp_path)
        assert not caplog.records
