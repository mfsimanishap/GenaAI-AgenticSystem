from langchain_core.tools import ArgsSchema, BaseTool
from pydantic import BaseModel, Field

from app.database.database import get_db
from app.services.product_service import ProductService


class ProductExistsInput(BaseModel):
    """Input schema for checking product existence.

    Attributes:
        product_id: Unique ID of the product to check.
    """

    product_id: str = Field(description="Unique ID of the product to check.")


class ProductExistsTool(BaseTool):
    """Tool for checking whether a product exists.

    Uses ProductService to retrieve product details
    and verify product existence in the database.
    """

    name: str = "check_product_exists"
    description: str = (
        "Check whether a product exists in the inventory. " "Requires the product ID."
    )
    args_schema: ArgsSchema | None = ProductExistsInput

    def _run(self, product_id: str) -> bool:
        """Check whether the specified product exists.

        Args:
            product_id: Unique ID of the product to check.

        Returns:
            True if the product exists, otherwise False.

        Raises:
            Exception: If an unexpected database error occurs.
        """
        db = next(get_db())

        try:
            product_service = ProductService(db)

            product_service.get_product(product_id)

            return True

        except ValueError:
            return False

        finally:
            db.close()


def get_product_tools() -> list[BaseTool]:
    """Create and return product management tools.

    Returns:
        A list containing the product existence checking tool.
    """
    return [ProductExistsTool()]
