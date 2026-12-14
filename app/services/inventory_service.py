"""Manage inventory stock checks and updates."""

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models.generated_models import Inventory
from app.services.product_service import ProductService


class InventoryService:
    """Handle inventory stock operations.

    Args:
        db: SQLAlchemy session used for database operations.
    """

    def __init__(self, db: Session):
        """Initialize the inventory service.

        Args:
            db: SQLAlchemy session used for database operations.
        """
        self.db = db
        self.product_service = ProductService(db)

    def deduct_stock(self, product_id: str, quantity: int) -> tuple[int, int]:
        """Deduct stock using a row lock.

        Args:
            product_id: Identifier of the product.
            quantity: Positive quantity to deduct.

        Returns:
            The previous and new stock quantities.

        Raises:
            ValueError: If the quantity is invalid, the product is missing,
                or insufficient stock is available.
        """
        if quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")

        product = self.product_service.get_product(product_id)

        if product is None:
            raise ValueError("Product does not exist.")

        if product.quantity_available < quantity:
            raise ValueError("Insufficient stock available.")

        previous_quantity = product.quantity_available
        product.quantity_available -= quantity
        product.last_updated = datetime.now(timezone.utc)

        return previous_quantity, product.quantity_available

    def restore_stock(self, product_id: str, quantity: int) -> tuple[int, int]:
        """Restore stock after an order is cancelled.

        Args:
            product_id: Identifier of the product.
            quantity: Positive quantity to restore.

        Returns:
            The previous and new stock quantities.

        Raises:
            ValueError: If the quantity is invalid or the product does not exist.
        """
        if quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")

        product = self.product_service.get_product(product_id)

        if product is None:
            raise ValueError("Product does not exist.")

        previous_quantity = product.quantity_available
        product.quantity_available += quantity
        product.last_updated = datetime.now(timezone.utc)

        return previous_quantity, product.quantity_available
