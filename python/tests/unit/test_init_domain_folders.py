"""Unit tests for rag/init_domain_folders.py module."""

from unittest.mock import patch

from kumbukumbu_rag.rag.path_config import init_all_domains, init_domain_folders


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
