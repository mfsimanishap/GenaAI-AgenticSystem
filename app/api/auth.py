"""Customer context selection endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session
from sqlalchemy import func, select

from app.database.database import get_db
from app.runtime_context import CustomerContext
from app.models.generated_models import Customers

router = APIRouter(prefix="/auth", tags=["Customer context"])


class LoginRequest(BaseModel):
    customer_name: str = Field(min_length=1)
    email: str = Field(min_length=1)

    @field_validator("customer_name", "email")
    @classmethod
    def reject_blank_credentials(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Must not be blank.")
        return value.strip()


@router.post(
    "/login",
    response_model=CustomerContext,
    summary="Select a customer context (does not authenticate)",
)
def login(
    request: LoginRequest,
    db: Annotated[Session, Depends(get_db)],
) -> CustomerContext:
    """Look up a customer by name and email and return its agent context."""
    customer = db.scalar(
        select(Customers).where(
            func.lower(func.trim(Customers.customer_name))
            == request.customer_name.strip().lower(),
            func.lower(func.trim(Customers.email))
            == request.email.strip().lower(),
        )
    )
    if customer is None:
        raise HTTPException(status_code=401, detail="Invalid customer name or email.")

    return CustomerContext(
        customer_id=customer.customer_id,
        customer_name=customer.customer_name,
        customer_email=customer.email,
    )
