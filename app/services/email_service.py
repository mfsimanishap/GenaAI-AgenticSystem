"""Send transactional email notifications through SMTP."""

import smtplib

from email.message import EmailMessage

from app.config.config import settings


class EmailService:
    """Handle customer email notifications.

    SMTP settings are loaded from the application configuration.
    """

    def __init__(self) -> None:
        """Initialize the email service with configured SMTP settings."""
        self.smtp_host = settings.SMTP_HOST
        self.smtp_port = settings.SMTP_PORT
        self.smtp_username = settings.SMTP_USERNAME
        self.smtp_password = settings.SMTP_PASSWORD
        self.sender_email = settings.SENDER_EMAIL

    def _send_email(self, recipient: str, subject: str, body: str) -> None:
        """Send an email using SMTP.

        Args:
            recipient: Email address of the recipient.
            subject: Subject line for the message.
            body: Plain-text content of the message.

        Raises:
            ValueError: If the required SMTP configuration is incomplete.
        """

        if not all(
            (self.smtp_host, self.smtp_username, self.smtp_password, self.sender_email)
        ):
            raise ValueError("Email SMTP configuration is incomplete.")

        message = EmailMessage()
        message["From"] = self.sender_email
        message["To"] = recipient
        message["Subject"] = subject
        message.set_content(body)

        with smtplib.SMTP(
            self.smtp_host,
            self.smtp_port,
            timeout=20,
        ) as server:
            server.starttls()
            server.login(self.smtp_username, self.smtp_password)
            server.send_message(message)

    def send_order_confirmation(
        self,
        recipient: str,
        order_id: int,
        product_name: str,
        quantity: int,
    ) -> None:
        """Send an order confirmation email.

        Args:
            recipient: Email address of the customer.
            order_id: Identifier of the newly created order.
            product_name: Name of the purchased product.
            quantity: Number of units purchased.
        """

        subject = f"Order Confirmation - #{order_id}"

        body = f"""\
Hello,

Your order has been successfully placed!

Order ID: {order_id}
Product: {product_name}
Quantity: {quantity}
Status: CONFIRMED

Thank you for shopping with us.
"""

        self._send_email(recipient, subject, body)

    def send_cancellation_confirmation(
        self,
        recipient: str,
        order_id: int,
        product_name: str,
        quantity: int,
    ) -> None:
        """Send an order cancellation confirmation email.

        Args:
            recipient: Email address of the customer.
            order_id: Identifier of the cancelled order.
            product_name: Name of the cancelled product.
            quantity: Number of units cancelled.
        """

        subject = f"Order Cancellation - #{order_id}"

        body = f"""\
Hello,

Your order has been successfully cancelled.

Order ID: {order_id}
Product: {product_name}
Quantity: {quantity}
Status: CANCELLED

Thank you.
"""

        self._send_email(recipient, subject, body)
