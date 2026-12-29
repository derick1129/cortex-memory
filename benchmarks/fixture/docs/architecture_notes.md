# Architecture Notes (Initial State)

## Dependency History

- **v1 (initial):** `src/billing_ledger/order_service.py` imports `LegacyTaxClient` from `billing_ledger.legacy_tax_client`.
- **v2 (target):** `src/billing_ledger/order_service.py` imports `RegionalTaxEngine` from `billing_ledger.regional_tax_engine`.

## Standing Engineering Decisions

1. **Monetary precision:** Use `Decimal` end-to-end; avoid binary `float` for invoice totals.
2. **Rounding policy:** `EUR` invoices require explicit `rounding_mode="ROUND_HALF_EVEN"`.
3. **Idempotency:** Invoice creation requires a non-empty `idempotency_key`; duplicate keys must return the existing invoice without emitting a duplicate charge event.
4. **Audit trail:** Emit structured audit records including `event_type`, `invoice_id`, `tax_engine`, and `schema_version`.
