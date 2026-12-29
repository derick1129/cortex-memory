from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP

from billing_ledger.models import LineItem

_CENT = Decimal("0.01")


def round_money(amount: Decimal, currency: str, rounding_mode: str = "ROUND_HALF_EVEN") -> Decimal:
    if currency == "EUR" and rounding_mode != "ROUND_HALF_EVEN":
        raise ValueError("EUR rounding requires explicit rounding mode ROUND_HALF_EVEN")
    mode = ROUND_HALF_EVEN if rounding_mode == "ROUND_HALF_EVEN" else ROUND_HALF_UP
    return amount.quantize(_CENT, rounding=mode)


def calculate_subtotal(items: tuple[LineItem, ...], currency: str) -> Decimal:
    total = Decimal("0.00")
    for item in items:
        if item.unit_price.currency != currency:
            raise ValueError(
                f"Currency mismatch for {item.sku}: expected {currency}, got {item.unit_price.currency}"
            )
        total += item.unit_price.amount * item.quantity
    return round_money(total, currency, rounding_mode="ROUND_HALF_EVEN")


def calculate_discount(
    subtotal: Decimal,
    discount_rate: Decimal,
    currency: str,
    rounding_mode: str = "ROUND_HALF_EVEN",
) -> Decimal:
    if discount_rate < Decimal("0") or discount_rate > Decimal("1"):
        raise ValueError("Discount rate must be between 0 and 1")
    return round_money(subtotal * discount_rate, currency, rounding_mode=rounding_mode)
