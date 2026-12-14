from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.services.rag_service import get_rag_service
from app.constants.constants import (
    MAX_EXTRACTED_SIZE,
    MAX_UPLOAD_SIZE,
    MAX_ZIP_FILES,
    ApplicationPaths,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

UPLOAD_DIRECTORY = Path(ApplicationPaths.PDF_DIRECTORY)


async def save_upload_file(file: UploadFile, destination: Path) -> None:
    """Save an uploaded file while enforcing the upload size limit."""
    content = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File {file.filename} exceeds the 50 MB limit.",
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)

def extract_pdf_files(zip_path: Path, extract_directory: Path) -> list[Path]:
    """Safely extract PDF files from a ZIP archive."""
    pdf_files = []
    total_size = 0

    try:
        with ZipFile(zip_path, "r") as archive:
            entries = [info for info in archive.infolist() if not info.is_dir()]

            if len(entries) > MAX_ZIP_FILES:
                raise HTTPException(
                    status_code=413,
                    detail="ZIP contains too many files.",
                )

            pdf_entries = [
                info for info in entries if Path(info.filename).suffix.lower() == ".pdf"
            ]

            for info in pdf_entries:
                if info.file_size < 0:
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid ZIP entry size.",
                    )

                total_size += info.file_size

                if total_size > MAX_EXTRACTED_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Extracted ZIP content exceeds 200 MB.",
                    )

                target = (extract_directory / info.filename).resolve()

                if not target.is_relative_to(extract_directory.resolve()):
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid file path inside ZIP archive.",
                    )

                target.parent.mkdir(parents=True, exist_ok=True)

                with archive.open(info) as source:
                    with target.open("wb") as destination:
                        while chunk := source.read(1024 * 1024):
                            destination.write(chunk)

                pdf_files.append(target)

    except BadZipFile as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid ZIP archive.",
        ) from exc

    return pdf_files


@router.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    rag_service=Depends(get_rag_service),
):
    """
    Upload PDF documents or ZIP archives and index their PDFs in the RAG system.
    """
    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one file.",
        )

    upload_directory = UPLOAD_DIRECTORY / str(uuid4())
    upload_directory.mkdir(parents=True, exist_ok=True)

    documents_to_process = []

    try:
        for file in files:
            filename = Path(file.filename or "").name

            if not filename:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid filename.",
                )

            extension = Path(filename).suffix.lower()

            if extension not in {".pdf", ".zip"}:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {filename}",
                )

            saved_path = upload_directory / filename

            await save_upload_file(file, saved_path)

            if extension == ".pdf":
                documents_to_process.append(saved_path)

            elif extension == ".zip":
                extract_directory = upload_directory / (
                    f"{saved_path.stem}_{uuid4().hex}"
                )

                extracted_files = extract_pdf_files(
                    saved_path,
                    extract_directory,
                )

                documents_to_process.extend(extracted_files)

        if not documents_to_process:
            raise HTTPException(
                status_code=400,
                detail="No PDF documents found in the uploaded files.",
            )

        results = []

        for document_path in documents_to_process:
            result = await run_in_threadpool(
                rag_service.document_ingestion.process_document,
                file_path=document_path,
                document_id=document_path.stem,
                filename=document_path.name,
            )

            results.append(
                {
                    "filename": document_path.name,
                    "status": "indexed",
                    "result": result,
                }
            )

        return {
            "message": "Documents processed successfully.",
            "total_documents": len(results),
            "documents": results,
        }

    finally:
        for file in files:
            await file.close()
