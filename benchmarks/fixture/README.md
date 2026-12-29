# Billing Ledger (Synthetic Benchmark Fixture)

This self-contained, stdlib-only package is a synthetic target repository for the CortexMemory 50-turn refactor benchmark. It contains no production code or secrets.

## Current Baseline Architecture (v1)

- `src/billing_ledger/models.py`: Dataclasses for `Money`, `LineItem`, `Order`, `Invoice`, and `CreditNote`.
- `src/billing_ledger/legacy_tax_client.py`: Deprecated flat-rate tax calculator (`LegacyTaxClient`) using float arithmetic.
- `src/billing_ledger/regional_tax_engine.py`: Target v2 regional tax engine (`RegionalTaxEngine`) using `Decimal` and `ROUND_HALF_EVEN`.
- `src/billing_ledger/pricing.py`: Subtotal, discount, and rounding helpers.
- `src/billing_ledger/repository.py`: In-memory invoice storage with idempotency key tracking.
- `src/billing_ledger/audit.py`: Structured audit event emitter.
- `src/billing_ledger/order_service.py`: Order-to-invoice orchestration (currently depends on `LegacyTaxClient`).
- `src/billing_ledger/cli.py`: Thin JSON CLI entry point.

## Refactor Goals

1. Migrate `order_service.py` from `legacy_tax_client` to `regional_tax_engine` while retaining `legacy_tax_client` as deprecated historical context until cleanup.
2. Standardize monetary rounding on `Decimal` with `ROUND_HALF_EVEN` (avoiding the repeatable EUR rounding error).
3. Preserve idempotency-key enforcement and structured audit events (`schema_version = "2.0"`).
4. Keep `python3 -m unittest discover -s tests -v` passing after migration.
