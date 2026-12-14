"""Create audit records for order and inventory changes."""

from app.models.generated_models import InventoryAudit, OrderAudit


class AuditService:
    """Handles order and inventory audit records.

    Args:
        db: Database session used to persist audit records.
    """

    def __init__(self, db):
        """Initialize the audit service.

        Args:
            db: Database session used to persist audit records.
        """
        self.db = db

    def record_order_change(
        self,
        order_id: int,
        previous_status: str | None,
        new_status: str,
        remarks: str | None = None,
    ) -> None:
        """Record an order status change.

        Args:
            order_id: Identifier of the order whose status changed.
            previous_status: Status assigned to the order before the change.
            new_status: Status assigned to the order after the change.
            remarks: Optional details describing the status change.
        """
        audit = OrderAudit(
            order_id=order_id,
            previous_status=previous_status,
            new_status=new_status,
            remarks=remarks,
        )

        self.db.add(audit)

    def record_inventory_change(
        self,
        product_id: str,
        change_type: str,
        quantity_changed: int,
        remarks: str | None = None,
    ) -> None:
        """Record an inventory stock change.

        Args:
            product_id: Identifier of the product whose inventory changed.
            change_type: Category describing the inventory adjustment.
            quantity_changed: Number of units added or removed.
            remarks: Optional details describing the inventory change.
        """
        audit = InventoryAudit(
            product_id=product_id,
            change_type=change_type,
            quantity_changed=quantity_changed,
            remarks=remarks,
        )

        self.db.add(audit)
