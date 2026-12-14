from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool, ArgsSchema

from app.services.rag_service import get_rag_service


class EnquiryInput(BaseModel):
    question: str = Field(
        description="The product question to answer from the indexed PDF documents."
    )


class ProductEnquiryTool(BaseTool):
    name: str = "search_product_documents"
    description: str = (
        "Search product PDF documents and return relevant specifications, "
        "features, dimensions, warranty, and other product information."
    )
    args_schema: ArgsSchema | None = EnquiryInput

    def _run(self, question: str) -> list[dict]:
        chunks = get_rag_service().retrieve(question=question, top_k=5)
        if not chunks:
            return []

        return [
            {
                "text": chunk.get("text", ""),
                "filename": chunk.get("metadata", {}).get("filename"),
                "page_number": chunk.get("metadata", {}).get("page_number"),
            }
            for chunk in chunks
        ]


def get_enquiry_tools() -> list[BaseTool]:
    return [ProductEnquiryTool()]
