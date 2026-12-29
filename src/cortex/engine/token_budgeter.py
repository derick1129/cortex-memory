from functools import lru_cache
from typing import Dict, List, Optional

import tiktoken

ENCODING_NAME = "cl100k_base"
HARD_TOKEN_CEILING = 2500


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def _validate_positive_budget(value: int, name: str = "max_tokens") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _format_section(section_title: str, content: str) -> str:
    return f"### {section_title}\n{content}\n"


def _join_sections(sections: List[str]) -> str:
    return "\n".join(sections)


class TokenBudgeter:
    def __init__(self, max_tokens: int = HARD_TOKEN_CEILING) -> None:
        validated_budget = _validate_positive_budget(max_tokens)
        self.max_tokens = min(validated_budget, HARD_TOKEN_CEILING)

    def estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(_get_encoding().encode(text, disallowed_special=()))

    def _trim_section_to_fit(
        self,
        packed_sections: List[str],
        section_title: str,
        content: str,
    ) -> Optional[str]:
        low = 1
        high = len(content)
        best_block: Optional[str] = None

        while low <= high:
            mid = (low + high) // 2
            trimmed = content[:mid].rstrip()
            if not trimmed:
                low = mid + 1
                continue
            block = _format_section(section_title, trimmed)
            rendered = _join_sections([*packed_sections, block])
            if self.estimate_tokens(rendered) <= self.max_tokens:
                best_block = block
                low = mid + 1
            else:
                high = mid - 1

        return best_block

    def pack(self, items: List[Dict[str, str]]) -> str:
        packed_sections: List[str] = []

        for item in items:
            raw_section = item.get("section")
            section_title = (
                raw_section.strip()
                if isinstance(raw_section, str) and raw_section.strip()
                else "Context"
            )
            content = item.get("content", "").strip()
            block = _format_section(section_title, content)
            rendered = _join_sections([*packed_sections, block])

            if self.estimate_tokens(rendered) <= self.max_tokens:
                packed_sections.append(block)
                continue

            if not content:
                break

            trimmed_block = self._trim_section_to_fit(packed_sections, section_title, content)
            if trimmed_block is not None:
                packed_sections.append(trimmed_block)
            break

        return _join_sections(packed_sections)
