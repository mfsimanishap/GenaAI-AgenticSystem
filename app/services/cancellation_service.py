"""Provide order cancellation and inventory restoration operations."""

import logging

from sqlalchemy.orm import Session

from app.models.generated_models import Customers, Inventory, Orders

from app.services.inventory_service import InventoryService
from app.services.audit_service import AuditService
from app.services.email_service import EmailService

logger = logging.getLogger(__name__)


class CancellationService:
    """Handle order cancellation and inventory restoration.

    Args:
        db: SQLAlchemy session used for database operations.
    """

    def __init__(self, db: Session):
        """Initialize the cancellation service and its dependencies.

        Args:
            db: SQLAlchemy session used for database operations.
        """
        self.db = db
        self.inventory_service = InventoryService(db)
        self.audit_service = AuditService(db)
        self.email_service = EmailService()

    def cancel_order(self, order_id: int) -> tuple[Orders, bool]:
        """Cancel an order and restore its inventory.

        Args:
            order_id: Identifier of the order to cancel.

        Returns:
            The cancelled order record and whether its confirmation email
            was sent successfully.

        Raises:
            ValueError: If the order is missing, already cancelled, or not confirmed.
        """

        try:
            order = (
                self.db.query(Orders)
                .filter(Orders.order_id == order_id)
                .with_for_update()
                .first()
            )

            if order is None:
                raise ValueError("Order does not exist.")

            if order.status == "CANCELLED":
                raise ValueError("Order is already cancelled.")

            if order.status != "CONFIRMED":
                raise ValueError("Only confirmed orders can be cancelled.")

            previous_status = order.status

            previous_quantity, new_quantity = self.inventory_service.restore_stock(
                order.product_id,
                order.quantity,
            )

            order.status = "CANCELLED"
            order.remarks = "Order cancelled."

            self.audit_service.record_order_change(
                order_id=order.order_id,
                previous_status=previous_status,
                new_status="CANCELLED",
                remarks="Order cancelled by customer.",
            )

            self.audit_service.record_inventory_change(
                product_id=order.product_id,
                change_type="ADD",
                quantity_changed=order.quantity,
                remarks=(
                    f"Stock restored for order {order.order_id}. "
                    f"Previous: {previous_quantity}, New: {new_quantity}"
                ),
            )

            customer = self.db.get(Customers, order.customer_id)
            product = self.db.get(Inventory, order.product_id)

            self.db.commit()
            self.db.refresh(order)

        except Exception:
            self.db.rollback()
            raise

        confirmation_email_sent = True
        try:
            if customer and product:
                self.email_service.send_cancellation_confirmation(
                    customer.email,
                    order.order_id,
                    product.product_name,
                    order.quantity,
                )
            else:
                confirmation_email_sent = False
        except Exception:
            logger.exception(
                "Order %s was cancelled, but confirmation email failed.",
                order.order_id,
            )
            confirmation_email_sent = False

        return order, confirmation_email_sent
