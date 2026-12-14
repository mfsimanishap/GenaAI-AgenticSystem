"""Provide product lookup operations."""

from sqlalchemy.orm import Session

from app.models.generated_models import Inventory


class ProductService:
    """Handle product lookup operations.

    Args:
        db: SQLAlchemy session used for database operations.
    """

    def __init__(self, db: Session):
        """Initialize the product service.

        Args:
            db: SQLAlchemy session used for database operations.
        """
        self.db = db

    def get_product(self, product_id: str) -> Inventory:
        """Retrieve a product by its identifier.

        Args:
            product_id: Unique ID of the product to retrieve.

        Returns:
            The matching inventory record.

        Raises:
            ValueError: If the product does not exist.
        """
        product = (
            self.db.query(Inventory)
            .filter(Inventory.product_id == product_id)
            .with_for_update()
            .first()
        )

        if product is None:
            raise ValueError(f"Product {product_id} does not exist.")

        return product

    def search_products(self, query: str) -> list[Inventory]:
        """Search inventory products by name."""
        if not query.strip():
            return []

        return (
            self.db.query(Inventory)
            .filter(Inventory.product_name.ilike(f"%{query.strip()}%"))
            .order_by(Inventory.product_name)
            .all()
        )

    def get_all_products(self) -> list[Inventory]:
        """Get all products"""
        return self.db.query(Inventory).all()
