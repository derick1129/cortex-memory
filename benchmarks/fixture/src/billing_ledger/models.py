from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(frozen=True)
class Money:
    amount: Decimal
    currency: str = "USD"


@dataclass(frozen=True)
class LineItem:
    sku: str
    quantity: int
    unit_price: Money


@dataclass(frozen=True)
class Order:
    order_id: str
    region: str
    currency: str
    idempotency_key: str
    items: tuple[LineItem, ...]
    discount_rate: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class Invoice:
    invoice_id: str
    order_id: str
    idempotency_key: str
    currency: str
    subtotal: Decimal
    discount_total: Decimal
    tax_total: Decimal
    grand_total: Decimal
    tax_engine: str
    line_count: int
    rounding_mode: str = "ROUND_HALF_EVEN"
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CreditNote:
    credit_note_id: str
    invoice_id: str
    amount: Decimal
    currency: str
    reason: str
