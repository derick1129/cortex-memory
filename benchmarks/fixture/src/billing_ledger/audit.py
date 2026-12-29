from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AuditRecord:
    event_type: str
    invoice_id: str
    tax_engine: str
    schema_version: str = "1.0"
    details: dict[str, str] = field(default_factory=dict)


class AuditLog:
    """In-memory structured audit event recorder."""

    def __init__(self, schema_version: str = "1.0") -> None:
        self.schema_version = schema_version
        self._records: list[AuditRecord] = []

    def emit(
        self,
        event_type: str,
        invoice_id: str,
        tax_engine: str,
        details: dict[str, str] | None = None,
    ) -> AuditRecord:
        record = AuditRecord(
            event_type=event_type,
            invoice_id=invoice_id,
            tax_engine=tax_engine,
            schema_version=self.schema_version,
            details=dict(details or {}),
        )
        self._records.append(record)
        return record

    def records(self) -> list[AuditRecord]:
        return list(self._records)
