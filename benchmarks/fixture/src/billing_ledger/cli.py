from __future__ import annotations

import json
from decimal import Decimal

from billing_ledger.models import LineItem, Money, Order
from billing_ledger.order_service import OrderService


def render_sample_invoice() -> str:
    service = OrderService()
    order = Order(
        order_id="sample-001",
        region="US",
        currency="USD",
        idempotency_key="idem-sample-001",
        items=(LineItem(sku="sku-1", quantity=2, unit_price=Money(Decimal("25.00"), "USD")),),
    )
    invoice = service.create_invoice(order)
    return json.dumps(
        {
            "invoice_id": invoice.invoice_id,
            "tax_engine": invoice.tax_engine,
            "subtotal": str(invoice.subtotal),
            "tax_total": str(invoice.tax_total),
            "grand_total": str(invoice.grand_total),
        },
        sort_keys=True,
    )


if __name__ == "__main__":
    print(render_sample_invoice())
