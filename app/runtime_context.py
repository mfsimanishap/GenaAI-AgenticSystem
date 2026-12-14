from dataclasses import dataclass


@dataclass
class CustomerContext:
    """Stores authenticated customer information."""

    customer_id: int
    customer_name: str
    customer_email: str
    session_id: str | None = None
