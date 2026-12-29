from __future__ import annotations

from decimal import Decimal


class LegacyTaxClient:
    """Deprecated v1 flat-rate tax calculator using legacy float math."""

    engine_name = "legacy_tax_client_v1"

    _FLAT_RATES: dict[str, float] = {
        "US": 0.08,
        "EU": 0.20,
        "GB": 0.20,
    }

    def calculate_tax(self, taxable_amount: Decimal, region: str, currency: str) -> Decimal:
        if currency == "EUR":
            raise ValueError("EUR rounding requires explicit rounding mode ROUND_HALF_EVEN")
        rate = self._FLAT_RATES.get(region.upper(), 0.0)
        computed = float(taxable_amount) * rate
        return Decimal(f"{computed:.2f}")
