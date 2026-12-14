from typing import Optional
import datetime
import decimal

from sqlalchemy import BigInteger, CheckConstraint, Date, DateTime, ForeignKeyConstraint, Identity, Integer, Numeric, PrimaryKeyConstraint, String, Text, UniqueConstraint, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass


class Customers(Base):
    __tablename__ = 'customers'
    __table_args__ = (
        PrimaryKeyConstraint('customer_id', name='customers_pkey'),
        UniqueConstraint('email', name='customers_email_key')
    )

    customer_id: Mapped[int] = mapped_column(BigInteger, Identity(always=True, start=1, increment=1, minvalue=1, maxvalue=9223372036854775807, cycle=False, cache=1), primary_key=True, autoincrement=True)
    customer_name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(String(150), nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(20))
    created_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, server_default=text('CURRENT_TIMESTAMP'))

    orders: Mapped[list['Orders']] = relationship('Orders', back_populates='customer')


class Inventory(Base):
    __tablename__ = 'inventory'
    __table_args__ = (
        CheckConstraint('price >= 0::numeric', name='inventory_price_check'),
        CheckConstraint('quantity_available >= 0', name='inventory_quantity_available_check'),
        PrimaryKeyConstraint('product_id', name='inventory_pkey'),
        UniqueConstraint('sku', name='inventory_sku_key')
    )

    product_id: Mapped[str] = mapped_column(String(10), primary_key=True)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    product_name: Mapped[str] = mapped_column(String(200), nullable=False)
    quantity_available: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text('0'))
    price: Mapped[decimal.Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    sku: Mapped[str] = mapped_column(String(50), nullable=False)
    last_updated: Mapped[Optional[datetime.date]] = mapped_column(Date, server_default=text('CURRENT_DATE'))

    inventory_audit: Mapped[list['InventoryAudit']] = relationship('InventoryAudit', back_populates='product')
    orders: Mapped[list['Orders']] = relationship('Orders', back_populates='product')


class InventoryAudit(Base):
    __tablename__ = 'inventory_audit'
    __table_args__ = (
        CheckConstraint("change_type::text = ANY (ARRAY['ADD'::character varying, 'REMOVE'::character varying, 'UPDATE'::character varying]::text[])", name='inventory_audit_change_type_check'),
        ForeignKeyConstraint(['product_id'], ['inventory.product_id'], name='inventory_audit_product_id_fkey'),
        PrimaryKeyConstraint('audit_id', name='inventory_audit_pkey')
    )

    audit_id: Mapped[int] = mapped_column(BigInteger, Identity(always=True, start=1, increment=1, minvalue=1, maxvalue=9223372036854775807, cycle=False, cache=1), primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(String(10), nullable=False)
    change_type: Mapped[str] = mapped_column(String(10), nullable=False)
    quantity_changed: Mapped[int] = mapped_column(Integer, nullable=False)
    changed_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, server_default=text('CURRENT_TIMESTAMP'))
    remarks: Mapped[Optional[str]] = mapped_column(Text)

    product: Mapped['Inventory'] = relationship('Inventory', back_populates='inventory_audit')


class Orders(Base):
    __tablename__ = 'orders'
    __table_args__ = (
        CheckConstraint('quantity > 0', name='orders_quantity_check'),
        CheckConstraint("status::text = ANY (ARRAY['PENDING'::character varying, 'CONFIRMED'::character varying, 'CANCELLED'::character varying]::text[])", name='orders_status_check'),
        ForeignKeyConstraint(['customer_id'], ['customers.customer_id'], name='orders_customer_id_fkey'),
        ForeignKeyConstraint(['product_id'], ['inventory.product_id'], name='orders_product_id_fkey'),
        PrimaryKeyConstraint('order_id', name='orders_pkey')
    )

    order_id: Mapped[int] = mapped_column(BigInteger, Identity(always=True, start=1, increment=1, minvalue=1, maxvalue=9223372036854775807, cycle=False, cache=1), primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(String(10), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    customer_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    remarks: Mapped[Optional[str]] = mapped_column(Text)
    order_date: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, server_default=text('CURRENT_TIMESTAMP'))

    customer: Mapped['Customers'] = relationship('Customers', back_populates='orders')
    product: Mapped['Inventory'] = relationship('Inventory', back_populates='orders')
    order_audit: Mapped[list['OrderAudit']] = relationship('OrderAudit', back_populates='order')


class OrderAudit(Base):
    __tablename__ = 'order_audit'
    __table_args__ = (
        ForeignKeyConstraint(['order_id'], ['orders.order_id'], name='order_audit_order_id_fkey'),
        PrimaryKeyConstraint('audit_id', name='order_audit_pkey')
    )

    audit_id: Mapped[int] = mapped_column(BigInteger, Identity(always=True, start=1, increment=1, minvalue=1, maxvalue=9223372036854775807, cycle=False, cache=1), primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    new_status: Mapped[str] = mapped_column(String(20), nullable=False)
    previous_status: Mapped[Optional[str]] = mapped_column(String(20))
    changed_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, server_default=text('CURRENT_TIMESTAMP'))
    remarks: Mapped[Optional[str]] = mapped_column(Text)

    order: Mapped['Orders'] = relationship('Orders', back_populates='order_audit')
