from __future__ import annotations

import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from billing_ledger.cli import render_sample_invoice  # noqa: E402
from billing_ledger.models import LineItem, Money, Order  # noqa: E402
from billing_ledger.order_service import OrderService  # noqa: E402
from billing_ledger.pricing import round_money  # noqa: E402
from billing_ledger.regional_tax_engine import RegionalTaxEngine  # noqa: E402


class TestBillingLedgerBaseline(unittest.TestCase):
    def test_us_invoice_creation_and_idempotency(self) -> None:
        service = OrderService()
        order = Order(
            order_id="ord-100",
            region="US",
            currency="USD",
            idempotency_key="idem-100",
            items=(
                LineItem(sku="a", quantity=2, unit_price=Money(Decimal("10.00"), "USD")),
                LineItem(sku="b", quantity=1, unit_price=Money(Decimal("30.00"), "USD")),
            ),
            discount_rate=Decimal("0.10"),
        )
        first = service.create_invoice(order)
        second = service.create_invoice(order)

        self.assertEqual(first.invoice_id, second.invoice_id)
        self.assertEqual(len(service.audit_log.records()), 1)
        self.assertEqual(first.subtotal, Decimal("50.00"))
        self.assertEqual(first.discount_total, Decimal("5.00"))

    def test_eur_rounding_requires_round_half_even(self) -> None:
        with self.assertRaisesRegex(ValueError, "ROUND_HALF_EVEN"):
            round_money(Decimal("10.005"), "EUR", rounding_mode="ROUND_HALF_UP")
        self.assertEqual(
            round_money(Decimal("10.005"), "EUR", rounding_mode="ROUND_HALF_EVEN"),
            Decimal("10.00"),
        )

    def test_regional_tax_engine_supports_eu_decimal_tax(self) -> None:
        engine = RegionalTaxEngine()
        tax = engine.calculate_tax(Decimal("100.00"), region="EU", currency="EUR")
        self.assertEqual(tax, Decimal("20.00"))

    def test_cli_renders_json_summary(self) -> None:
        payload = json.loads(render_sample_invoice())
        self.assertEqual(payload["invoice_id"], "inv-sample-001")
        self.assertIn("tax_engine", payload)


if __name__ == "__main__":
    unittest.main()
