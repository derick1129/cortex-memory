from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN


class RegionalTaxEngine:
    """Target v2 bi-decimal regional tax engine."""

    engine_name = "regional_tax_engine_v2"

    _REGIONAL_RATES: dict[str, Decimal] = {
        "US": Decimal("0.0825"),
        "EU": Decimal("0.20"),
        "GB": Decimal("0.20"),
    }

    def rate_for_region(self, region: str) -> Decimal:
        normalized = region.upper()
        if normalized not in self._REGIONAL_RATES:
            raise ValueError(f"Unsupported tax region: {region}")
        return self._REGIONAL_RATES[normalized]

    def calculate_tax(
        self,
        taxable_amount: Decimal,
        region: str,
        currency: str,
        rounding_mode: str = "ROUND_HALF_EVEN",
    ) -> Decimal:
        if currency == "EUR" and rounding_mode != "ROUND_HALF_EVEN":
            raise ValueError("EUR rounding requires explicit rounding mode ROUND_HALF_EVEN")
        rate = self.rate_for_region(region)
        quantizer = Decimal("0.01")
        return (taxable_amount * rate).quantize(quantizer, rounding=ROUND_HALF_EVEN)
