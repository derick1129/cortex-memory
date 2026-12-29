from __future__ import annotations

from billing_ledger.models import CreditNote, Invoice


class InvoiceRepository:
    """In-memory repository enforcing idempotency keys on invoice creation."""

    def __init__(self) -> None:
        self._by_id: dict[str, Invoice] = {}
        self._by_idempotency_key: dict[str, str] = {}
        self._credit_notes: list[CreditNote] = []

    def get_by_idempotency_key(self, idempotency_key: str) -> Invoice | None:
        invoice_id = self._by_idempotency_key.get(idempotency_key)
        if invoice_id is None:
            return None
        return self._by_id[invoice_id]

    def save(self, invoice: Invoice) -> Invoice:
        if not invoice.idempotency_key.strip():
            raise ValueError("Invoice idempotency_key must not be empty")
        existing = self.get_by_idempotency_key(invoice.idempotency_key)
        if existing is not None:
            return existing
        self._by_id[invoice.invoice_id] = invoice
        self._by_idempotency_key[invoice.idempotency_key] = invoice.invoice_id
        return invoice

    def save_credit_note(self, credit_note: CreditNote) -> CreditNote:
        if credit_note.invoice_id not in self._by_id:
            raise KeyError(f"Unknown invoice_id: {credit_note.invoice_id}")
        self._credit_notes.append(credit_note)
        return credit_note

    def all_invoices(self) -> list[Invoice]:
        return list(self._by_id.values())

    def all_credit_notes(self) -> list[CreditNote]:
        return list(self._credit_notes)
