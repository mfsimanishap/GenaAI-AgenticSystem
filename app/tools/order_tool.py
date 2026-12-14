from typing import Type

from langchain_core.tools import BaseTool, ArgsSchema
from pydantic import BaseModel, Field
from langgraph.runtime import get_runtime

from app.database.database import get_db
from app.runtime_context import CustomerContext
from app.services.cancellation_service import CancellationService
from app.services.order_service import OrderService
from app.services.audit_service import AuditService
from app.tools.product_tool import get_product_tools


class PlaceOrderInput(BaseModel):
    """Input schema for placing a customer order.

    Attributes:
        product_id: ID of the product being ordered.
        quantity: Number of units to order.
        remarks: Optional remarks associated with the order.
    """

    product_id: str = Field(description="Unique ID of the product to order.")
    quantity: int = Field(
        gt=0,
        description="Number of product units to order. Must be greater than zero.",
    )
    remarks: str | None = Field(
        default=None,
        description="Optional remarks associated with the order.",
    )


class UpdateOrderInput(BaseModel):
    """Input schema for updating an existing customer order.

    Attributes:
        order_id: ID of the existing order to update.
        product_id: ID of the new or existing product.
        quantity: Updated number of product units.
        remarks: Optional updated remarks for the order.
    """

    order_id: int = Field(description="Unique ID of the existing order to update.")
    product_id: str = Field(
        description="Unique ID of the product for the updated order."
    )
    quantity: int = Field(
        gt=0,
        description="Updated order quantity. Must be greater than zero.",
    )
    remarks: str | None = Field(
        default=None,
        description="Optional updated remarks associated with the order.",
    )


class CancelOrderInput(BaseModel):
    """Input schema for cancelling an order."""

    order_id: int = Field(
        gt=0,
        description="Positive ID of the confirmed order to cancel.",
    )


class OrderAuditInput(BaseModel):
    """Input schema for recording order status changes.

    Attributes:
        order_id: ID of the order being audited.
        previous_status: Previous status of the order, if available.
        new_status: New status assigned to the order.
        remarks: Optional explanation for the status change.
    """

    order_id: int = Field(description="Unique ID of the order being audited.")
    previous_status: str | None = Field(
        default=None,
        description="Previous order status, if available.",
    )
    new_status: str = Field(description="New status assigned to the order.")
    remarks: str | None = Field(
        default=None,
        description="Optional remarks explaining the status change.",
    )


class PlaceOrderTool(BaseTool):
    """Tool for placing new customer orders.

    Uses OrderService to validate customer and product details, check inventory availability, create the order, and process the associated audit and confirmation operations.
    """

    name: str = "place_order"
    description: str = (
        "Place a new customer order. "
        "Uses the selected customer context and requires product ID and quantity. "
        "Validates the customer and product, checks stock availability, "
        "creates the order, and sends an order confirmation email."
    )

    args_schema: ArgsSchema | None = PlaceOrderInput

    def _run(
        self,
        product_id: str,
        quantity: int,
        remarks: str | None = None,
    ) -> dict:
        """Execute the customer order placement operation."""
        customer_id = get_runtime(CustomerContext).context.customer_id
        db = next(get_db())

        try:
            service = OrderService(db)

            order, confirmation_email_sent = service.place_order(
                customer_id,
                product_id,
                quantity,
                remarks,
            )

            return {
                "order_id": order.order_id,
                "status": order.status,
                "confirmation_email_sent": confirmation_email_sent,
                "message": (
                    "Order placed successfully."
                    if confirmation_email_sent
                    else "Order placed successfully, but the confirmation email failed."
                ),
            }

        finally:
            db.close()


class UpdateOrderTool(BaseTool):
    """Tool for updating existing customer orders.

    Uses OrderService to retrieve and validate an existing order,
    update its product or quantity, and adjust inventory accordingly.
    """

    name: str = "update_order"
    description: str = (
        "Update an existing confirmed customer order. "
        "Requires order ID, product ID, and updated quantity. "
        "Validates the order and product, adjusts inventory, "
        "and updates the order details."
    )
    args_schema: ArgsSchema | None = UpdateOrderInput

    def _run(
        self,
        order_id: int,
        product_id: str,
        quantity: int,
        remarks: str | None = None,
    ) -> dict:
        """Execute the existing order update operation.

        Args:
            order_id: ID of the existing order to update.
            product_id: ID of the new or existing product.
            quantity: Updated number of product units.
            remarks: Optional updated remarks associated with the order.

        Returns:
            A dictionary containing the order ID, updated order status,
            and success message.

        Raises:
            ValueError: If the order or product does not exist,
                the order cannot be updated, or quantity is invalid.
        """
        db = next(get_db())

        try:
            service = OrderService(db)

            order = service.update_order(
                order_id,
                product_id,
                quantity,
                remarks,
            )

            return {
                "order_id": order.order_id,
                "status": order.status,
                "message": "Order updated successfully.",
            }

        finally:
            db.close()


class CancelOrderTool(BaseTool):
    """Cancel a confirmed order and restore its reserved inventory."""

    name: str = "cancel_order"
    description: str = (
        "Cancel a confirmed order using its positive order ID. "
        "Restores the reserved inventory and sends a cancellation confirmation "
        "when the order's customer and product are available."
    )
    args_schema: ArgsSchema | None = CancelOrderInput

    def _run(self, order_id: int) -> dict[str, int | str]:
        """Cancel an order and return its final status."""
        db = next(get_db())

        try:
            service = CancellationService(db)
            order, confirmation_email_sent = service.cancel_order(order_id)
            return {
                "order_id": order.order_id,
                "status": order.status,
                "confirmation_email_sent": confirmation_email_sent,
                "message": (
                    "Order cancelled successfully."
                    if confirmation_email_sent
                    else "Order cancelled successfully, but the confirmation email failed."
                ),
            }
        finally:
            db.close()


class OrderAuditTool(BaseTool):
    """Tool for recording customer order status changes.

    Uses AuditService to create an audit record containing
    the previous status, new status, and associated remarks.
    """

    name: str = "order_audit"
    description: str = (
        "Record an order status change in the audit log. "
        "Requires an order ID and new status. "
        "Can also include the previous status and optional remarks."
    )
    args_schema: ArgsSchema | None = OrderAuditInput

    def _run(
        self,
        order_id: int,
        previous_status: str | None = None,
        new_status: str = "",
        remarks: str | None = None,
    ) -> str:
        """Execute the order status audit operation.

        Args:
            order_id: ID of the order being audited.
            previous_status: Previous status of the order.
            new_status: New status assigned to the order.
            remarks: Optional explanation for the status change.

        Returns:
            A confirmation message indicating that the audit
            record was created.

        Raises:
            Exception: If the audit record cannot be created.
        """
        db = next(get_db())

        try:
            service = AuditService(db)

            service.record_order_change(
                order_id,
                previous_status,
                new_status,
                remarks,
            )

            return f"Audit recorded successfully for order {order_id}."

        finally:
            db.close()


def get_order_tools() -> list[BaseTool]:
    """Create and return customer order management tools.

    Returns:
        A list containing tools for placing orders, updating
        existing orders, and recording order audit information.
    """
    return [
        *get_product_tools(),
        PlaceOrderTool(),
        UpdateOrderTool(),
        OrderAuditTool(),
        CancelOrderTool(),
    ]
