from __future__ import annotations

from billing_ledger.audit import AuditLog
from billing_ledger.legacy_tax_client import LegacyTaxClient
from billing_ledger.models import Invoice, Order
from billing_ledger.pricing import calculate_discount, calculate_subtotal, round_money
from billing_ledger.repository import InvoiceRepository


class OrderService:
    """Orchestrates order pricing, tax calculation, persistence, and auditing."""

    def __init__(
        self,
        repository: InvoiceRepository | None = None,
        audit_log: AuditLog | None = None,
        tax_client: LegacyTaxClient | None = None,
    ) -> None:
        self.repository = repository or InvoiceRepository()
        self.audit_log = audit_log or AuditLog()
        self.tax_client = tax_client or LegacyTaxClient()

    def create_invoice(self, order: Order, rounding_mode: str = "ROUND_HALF_EVEN") -> Invoice:
        if not order.idempotency_key.strip():
            raise ValueError("Order idempotency_key must not be empty")

        existing = self.repository.get_by_idempotency_key(order.idempotency_key)
        if existing is not None:
            return existing

        subtotal = calculate_subtotal(order.items, order.currency)
        discount_total = calculate_discount(
            subtotal,
            order.discount_rate,
            order.currency,
            rounding_mode=rounding_mode,
        )
        taxable = subtotal - discount_total
        tax_total = self.tax_client.calculate_tax(taxable, order.region, order.currency)
        grand_total = round_money(
            taxable + tax_total,
            order.currency,
            rounding_mode=rounding_mode,
        )

        invoice = Invoice(
            invoice_id=f"inv-{order.order_id}",
            order_id=order.order_id,
            idempotency_key=order.idempotency_key,
            currency=order.currency,
            subtotal=subtotal,
            discount_total=discount_total,
            tax_total=tax_total,
            grand_total=grand_total,
            tax_engine=self.tax_client.engine_name,
            line_count=len(order.items),
            rounding_mode=rounding_mode,
        )
        saved = self.repository.save(invoice)
        self.audit_log.emit(
            event_type="invoice_created",
            invoice_id=saved.invoice_id,
            tax_engine=saved.tax_engine,
            details={"currency": saved.currency, "region": order.region},
        )
        return saved
