from langchain_core.documents import Document
import pymupdf
from pathlib import Path

from app.constants.constants import ApplicationPaths


def load_documents(file_path: Path) -> list[dict]:
    """Load one PDF and return its pages in ingestion format."""
    file_path = Path(file_path)
    pages: list[dict] = []

    if not file_path.is_file():
        raise FileNotFoundError(f"PDF document not found: {file_path}")

    try:
        with pymupdf.open(file_path) as pdf:
            for page_number in range(pdf.page_count):
                page = pdf.load_page(page_number)
                pages.append(
                    {
                        "text": str(page.get_text()),
                        "page_number": page_number,
                    }
                )
    except Exception as exc:
        raise RuntimeError(f"Failed to load PDF: {file_path}") from exc

    return pages


class DocumentLoader:
    """Loads PDF documents from the configured PDF directory."""

    def __init__(self):
        """Initialize the document loader."""
        self.pdf_directory = ApplicationPaths.PDF_DIRECTORY

    def load_documents(self) -> list[Document]:
        """
        Load all PDF files from the configured directory.

        Returns:
            list[Document]: Extracted PDF pages as LangChain documents.
        """
        all_documents = []

        for pdf_file in self.pdf_directory.rglob("*.pdf"):
            try:
                with pymupdf.open(pdf_file) as pdf:
                    for page_number in range(pdf.page_count):
                        page = pdf.load_page(page_number)

                        document = Document(
                            page_content=str(page.get_text()),
                            metadata={
                                "source": str(pdf_file),
                                "filename": pdf_file.name,
                                "page": page_number,
                            },
                        )

                        all_documents.append(document)
            except Exception:
                raise Exception("Failed to load PDF: %s", pdf_file)

        return all_documents
