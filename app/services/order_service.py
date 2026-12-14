"""Handle customer order placement, update, and cancellation operations."""

import logging

from sqlalchemy.orm import Session

from app.models.generated_models import Customers, Orders
from app.services.email_service import EmailService
from app.services.product_service import ProductService
from app.services.inventory_service import InventoryService
from app.services.audit_service import AuditService

logger = logging.getLogger(__name__)


class OrderService:
    """Handle customer order placement, updates, and cancellations.

    Args:
        db: SQLAlchemy session used for database operations.
    """

    def __init__(self, db: Session):
        """Initialize the order service and its dependencies.

        Args:
            db: SQLAlchemy session used for database operations.
        """
        self.db = db
        self.product_service = ProductService(db)
        self.inventory_service = InventoryService(db)
        self.audit_service = AuditService(db)
        self.email_service = EmailService()

    def place_order(
        self,
        customer_id: int,
        product_id: str,
        quantity: int,
        remarks: str | None = None,
    ) -> Orders:
        """Create an order and deduct the required inventory.

        Args:
            customer_id: Identifier of the customer placing the order.
            product_id: Identifier of the product being ordered.
            quantity: Number of units to order.
            remarks: Optional remarks associated with the order.

        Returns:
            The newly created order record.

        Raises:
            ValueError: If the customer or product does not exist,
                or inventory is insufficient.
            RuntimeError: If the confirmation email fails after
                the order has been created.
        """
        if quantity <= 0:
            raise ValueError("Order quantity must be greater than zero.")

        try:
            customer = self.db.get(Customers, customer_id)

            if customer is None:
                raise ValueError(f"Customer {customer_id} does not exist.")

            product = self.product_service.get_product(product_id)

            previous_quantity, new_quantity = self.inventory_service.deduct_stock(
                product_id,
                quantity,
            )

            order = Orders(
                customer_id=customer_id,
                product_id=product_id,
                quantity=quantity,
                status="CONFIRMED",
                remarks=remarks,
            )

            self.db.add(order)
            self.db.flush()

            self.audit_service.record_order_change(
                order_id=order.order_id,
                previous_status=None,
                new_status="CONFIRMED",
                remarks="New order placed.",
            )

            self.audit_service.record_inventory_change(
                product_id=product_id,
                change_type="REMOVE",
                quantity_changed=-quantity,
                remarks=(
                    f"Stock deducted for order {order.order_id}. "
                    f"Previous: {previous_quantity}, "
                    f"New: {new_quantity}"
                ),
            )

            self.db.commit()
            self.db.refresh(order)

        except Exception:
            self.db.rollback()
            logger.exception("Failed to place order")
            raise

        try:
            self.email_service.send_order_confirmation(
                customer.email,
                order.order_id,
                product.product_name,
                quantity,
            )

        except Exception as exc:
            logger.exception(
                "Order %s was created, but confirmation email failed.",
                order.order_id,
            )

            raise RuntimeError(
                f"Order {order.order_id} was created, " "but confirmation email failed."
            ) from exc

        return order

    def update_order(
        self,
        order_id: int,
        product_id: str,
        quantity: int,
        remarks: str | None = None,
    ) -> Orders:
        """Update an existing confirmed order and adjust inventory.

        Args:
            order_id: Identifier of the order to update.
            product_id: New product identifier.
            quantity: New order quantity.
            remarks: Updated remarks associated with the order.

        Returns:
            The updated order record.

        Raises:
            ValueError: If the order or product does not exist,
                the order is not confirmed, or quantity is invalid.
        """
        if quantity <= 0:
            raise ValueError("Order quantity must be greater than zero.")

        try:
            order = (
                self.db.query(Orders)
                .filter(Orders.order_id == order_id)
                .with_for_update()
                .first()
            )

            if order is None:
                raise ValueError(f"Order {order_id} does not exist.")

            if order.status != "CONFIRMED":
                raise ValueError(
                    f"Order {order_id} cannot be updated "
                    f"because its status is {order.status}."
                )

            self.product_service.get_product(product_id)

            old_product_id = order.product_id
            old_quantity = order.quantity

            if old_product_id == product_id:

                if quantity > old_quantity:
                    additional_quantity = quantity - old_quantity

                    previous_stock, new_stock = self.inventory_service.deduct_stock(
                        product_id,
                        additional_quantity,
                    )

                    self.audit_service.record_inventory_change(
                        product_id=product_id,
                        change_type="REMOVE",
                        quantity_changed=-additional_quantity,
                        remarks=(
                            f"Additional stock deducted for "
                            f"updated order {order_id}. "
                            f"Previous: {previous_stock}, "
                            f"New: {new_stock}"
                        ),
                    )

                elif quantity < old_quantity:
                    restored_quantity = old_quantity - quantity

                    previous_stock, new_stock = self.inventory_service.restore_stock(
                        old_product_id,
                        restored_quantity,
                    )

                    self.audit_service.record_inventory_change(
                        product_id=old_product_id,
                        change_type="ADD",
                        quantity_changed=restored_quantity,
                        remarks=(
                            f"Stock restored for updated order "
                            f"{order_id}. "
                            f"Previous: {previous_stock}, "
                            f"New: {new_stock}"
                        ),
                    )

            else:
                previous_stock, new_stock = self.inventory_service.restore_stock(
                    old_product_id,
                    old_quantity,
                )

                self.audit_service.record_inventory_change(
                    product_id=old_product_id,
                    change_type="ADD",
                    quantity_changed=old_quantity,
                    remarks=(
                        f"Old product stock restored for "
                        f"updated order {order_id}. "
                        f"Previous: {previous_stock}, "
                        f"New: {new_stock}"
                    ),
                )

                previous_stock, new_stock = self.inventory_service.deduct_stock(
                    product_id,
                    quantity,
                )

                self.audit_service.record_inventory_change(
                    product_id=product_id,
                    change_type="REMOVE",
                    quantity_changed=-quantity,
                    remarks=(
                        f"New product stock deducted for "
                        f"updated order {order_id}. "
                        f"Previous: {previous_stock}, "
                        f"New: {new_stock}"
                    ),
                )

            order.product_id = product_id
            order.quantity = quantity
            order.remarks = remarks

            self.db.commit()
            self.db.refresh(order)

            logger.info(
                "Order %s updated successfully.",
                order_id,
            )

            return order

        except Exception:
            self.db.rollback()
            logger.exception(
                "Failed to update order %s",
                order_id,
            )
            raise

    def cancel_order(self, order_id: int) -> Orders:
        """Cancel a confirmed order and restore the reserved inventory.

        Args:
            order_id: Identifier of the order to cancel.

        Returns:
            The updated order record.

        Raises:
            ValueError: If the order does not exist or cannot be cancelled.
        """
        if not order_id or order_id <= 0:
            raise ValueError("Please provide a valid order ID.")

        try:
            order = (
                self.db.query(Orders)
                .filter(Orders.order_id == order_id)
                .with_for_update()
                .first()
            )

            if order is None:
                raise ValueError(f"Order {order_id} does not exist.")

            if order.status != "CONFIRMED":
                raise ValueError(
                    f"Order {order_id} cannot be cancelled "
                    f"because its status is {order.status}."
                )

            previous_status = order.status

            previous_stock, new_stock = self.inventory_service.restore_stock(
                order.product_id,
                order.quantity,
            )

            self.audit_service.record_inventory_change(
                product_id=order.product_id,
                change_type="ADD",
                quantity_changed=order.quantity,
                remarks=(
                    f"Stock restored for cancelled order {order_id}. "
                    f"Previous: {previous_stock}, "
                    f"New: {new_stock}"
                ),
            )

            order.status = "CANCELLED"

            self.audit_service.record_order_change(
                order_id=order_id,
                previous_status=previous_status,
                new_status="CANCELLED",
                remarks="Order cancelled and inventory restored.",
            )

            self.db.commit()
            self.db.refresh(order)

            logger.info(
                "Order %s cancelled successfully.",
                order_id,
            )

            return order

        except Exception:
            self.db.rollback()
            logger.exception(
                "Failed to cancel order %s.",
                order_id,
            )
            raise
