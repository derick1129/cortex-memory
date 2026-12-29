from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr, ValidationError

from cortex.config import CortexConfig
from cortex.core.models import (
    EpisodeReconciliation,
    EpisodicEvent,
    EventType,
    OutcomeStatus,
    ReconciliationAction,
    derive_decision_id,
)
from cortex.engine.consolidation_daemon import ConsolidationDaemon
from cortex.engine.reflection import (
    AnthropicReflectionProvider,
    DEFAULT_REFLECTION_TIMEOUT_SECONDS,
    REFLECTION_SYSTEM_PROMPT,
    ReflectionValidationError,
    build_reflection_provider,
    capture_reflection_usage,
    extract_anthropic_usage,
    parse_reflection_response,
)


def _make_episode(
    event_id: UUID | None = None,
    valid_time: datetime | None = None,
    event_type: EventType = EventType.FILE_EDIT,
    target_entity: str | None = "src/auth.py",
    payload: dict | None = None,
) -> EpisodicEvent:
    return EpisodicEvent(
        event_id=event_id or uuid4(),
        session_id="sess_1",
        turn_index=1,
        valid_time=valid_time or datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
        event_type=event_type,
        target_entity=target_entity,
        payload=payload or {"diff": "+def login(): pass"},
        outcome_status=OutcomeStatus.SUCCESS,
    )


class _FakeAnthropicMessages:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return await self._handler(**kwargs)


class _FakeAnthropicClient:
    def __init__(self, handler):
        self.messages = _FakeAnthropicMessages(handler)


def _text_response(text: str):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


@pytest.mark.asyncio
async def test_reflection_validates_complete_batch():
    ep1 = _make_episode(
        event_id=UUID("00000000-0000-0000-0000-000000000001"),
        valid_time=datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
        event_type=EventType.FILE_EDIT,
        target_entity="src/auth.py",
    )
    ep2 = _make_episode(
        event_id=UUID("00000000-0000-0000-0000-000000000002"),
        valid_time=datetime(2026, 12, 30, 12, 1, tzinfo=timezone.utc),
        event_type=EventType.TOOL_CALL,
        target_entity=None,
        payload={"cmd": "ls"},
    )

    response_payload = [
        {
            "event_id": str(ep2.event_id),
            "instructions": [
                {
                    "action": "NOOP",
                    "target_type": "NODE",
                    "reasoning": "Transient directory listing",
                }
            ],
        },
        {
            "event_id": str(ep1.event_id),
            "instructions": [
                {
                    "action": "ADD",
                    "target_type": "NODE",
                    "node_data": {
                        "id": "src/auth.py",
                        "name": "auth.py",
                        "labels": ["CodeEntity"],
                        "properties": {"path": "src/auth.py"},
                    },
                    "reasoning": "Created auth module",
                }
            ],
        },
    ]

    async def handler(**kwargs):
        return _text_response(json.dumps(response_payload))

    client = _FakeAnthropicClient(handler)
    provider = AnthropicReflectionProvider(
        model="fake-model",
        api_key="fake-key",
        client=client,
    )

    results = await provider.reflect([ep1, ep2])

    assert [r.event_id for r in results] == [ep1.event_id, ep2.event_id]
    assert results[0].instructions[0].action == ReconciliationAction.ADD
    assert results[1].instructions[0].action == ReconciliationAction.NOOP

    # Verify ordered episode data and timeout were passed to the client
    assert len(client.messages.calls) == 1
    call = client.messages.calls[0]
    assert call["model"] == "fake-model"
    assert call["timeout"] == DEFAULT_REFLECTION_TIMEOUT_SECONDS
    user_text = call["messages"][0]["content"]
    assert user_text.index(str(ep1.event_id)) < user_text.index(str(ep2.event_id))
    assert ep1.valid_time.isoformat() in user_text
    assert ep2.valid_time.isoformat() in user_text
    assert "file_edit" in user_text
    assert "tool_call" in user_text


def _build_valid_cases():
    id1 = "00000000-0000-0000-0000-000000000001"
    id2 = "00000000-0000-0000-0000-000000000002"
    unknown = "99999999-9999-9999-9999-999999999999"
    noop_2 = {
        "event_id": id2,
        "instructions": [{"action": "NOOP", "target_type": "NODE", "reasoning": "noop"}],
    }
    noop_1 = {
        "event_id": id1,
        "instructions": [{"action": "NOOP", "target_type": "NODE", "reasoning": "noop"}],
    }
    return [
        ("malformed_json", "{not valid json"),
        ("non_list_json", json.dumps({"event_id": id1, "instructions": []})),
        (
            "unknown_uuid",
            json.dumps(
                [
                    noop_1,
                    {
                        "event_id": unknown,
                        "instructions": [{"action": "NOOP", "target_type": "NODE", "reasoning": "noop"}],
                    },
                ]
            ),
        ),
        ("missing_episode", json.dumps([noop_1])),
        ("repeated_episode", json.dumps([noop_1, noop_1, noop_2])),
        (
            "add_node_missing_node_data",
            json.dumps(
                [
                    {
                        "event_id": id1,
                        "instructions": [{"action": "ADD", "target_type": "NODE", "reasoning": "bad"}],
                    },
                    noop_2,
                ]
            ),
        ),
        (
            "add_relationship_missing_rel_data",
            json.dumps(
                [
                    {
                        "event_id": id1,
                        "instructions": [
                            {"action": "ADD", "target_type": "RELATIONSHIP", "reasoning": "bad"}
                        ],
                    },
                    noop_2,
                ]
            ),
        ),
        (
            "delete_relationship_missing_fields",
            json.dumps(
                [
                    {
                        "event_id": id1,
                        "instructions": [
                            {
                                "action": "DELETE",
                                "target_type": "RELATIONSHIP",
                                "source_id": "a",
                                "reasoning": "bad",
                            }
                        ],
                    },
                    noop_2,
                ]
            ),
        ),
        (
            "unapproved_relationship_type",
            json.dumps(
                [
                    {
                        "event_id": id1,
                        "instructions": [
                            {
                                "action": "ADD",
                                "target_type": "RELATIONSHIP",
                                "relationship_data": {
                                    "source_id": "src/a.py",
                                    "target_id": "src/b.py",
                                    "rel_type": "ARBITRARY_EDGE",
                                    "confidence": 0.9,
                                },
                                "reasoning": "bad edge",
                            }
                        ],
                    },
                    noop_2,
                ]
            ),
        ),
        (
            "unapproved_node_label",
            json.dumps(
                [
                    {
                        "event_id": id1,
                        "instructions": [
                            {
                                "action": "ADD",
                                "target_type": "NODE",
                                "node_data": {
                                    "id": "src/a.py",
                                    "name": "a.py",
                                    "labels": ["ArbitraryLabel"],
                                },
                                "reasoning": "bad label",
                            }
                        ],
                    },
                    noop_2,
                ]
            ),
        ),
        (
            "reserved_node_property",
            json.dumps(
                [
                    {
                        "event_id": id1,
                        "instructions": [
                            {
                                "action": "ADD",
                                "target_type": "NODE",
                                "node_data": {
                                    "id": "src/a.py",
                                    "name": "a.py",
                                    "labels": ["CodeEntity"],
                                    "properties": {"valid_from": "2020-01-01T00:00:00Z"},
                                },
                                "reasoning": "overwrite attempt",
                            }
                        ],
                    },
                    noop_2,
                ]
            ),
        ),
        (
            "reserved_relationship_property",
            json.dumps(
                [
                    {
                        "event_id": id1,
                        "instructions": [
                            {
                                "action": "ADD",
                                "target_type": "RELATIONSHIP",
                                "relationship_data": {
                                    "source_id": "src/a.py",
                                    "target_id": "src/b.py",
                                    "rel_type": "DEPENDS_ON",
                                    "properties": {"confidence": 0.0},
                                },
                                "reasoning": "overwrite attempt",
                            }
                        ],
                    },
                    noop_2,
                ]
            ),
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("case_name,raw_output", _build_valid_cases())
async def test_reflection_rejects_invalid_output(case_name: str, raw_output: str):
    ep1 = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000001"))
    ep2 = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000002"))

    async def handler(**kwargs):
        return _text_response(raw_output)

    provider = AnthropicReflectionProvider(
        model="fake-model",
        api_key="fake-key",
        client=_FakeAnthropicClient(handler),
    )

    from contextlib import asynccontextmanager

    complete_mock = AsyncMock()

    class _Batch:
        episodes = [ep1, ep2]
        complete = complete_mock

    class _FakePg:
        @asynccontextmanager
        async def claim_batch(self, limit=25, session_id=None):
            yield _Batch()

    mock_pg = _FakePg()
    mock_neo4j = AsyncMock()
    mock_neo4j.applied_episode_ids.return_value = set()

    daemon = ConsolidationDaemon(
        postgres_store=mock_pg,
        neo4j_store=mock_neo4j,
        reflection_provider=provider,
    )

    with pytest.raises((ReflectionValidationError, ValueError)):
        await daemon.run_cycle(limit=10)

    mock_neo4j.apply_episode_reconciliations.assert_not_called()
    mock_neo4j.upsert_node.assert_not_called()
    mock_neo4j.create_bi_temporal_relationship.assert_not_called()
    mock_neo4j.invalidate_relationship.assert_not_called()
    complete_mock.assert_not_awaited()


def test_reflection_derives_deterministic_decision_id():
    ep = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000042"))
    raw = json.dumps(
        [
            {
                "event_id": str(ep.event_id),
                "instructions": [
                    {
                        "action": "ADD",
                        "target_type": "NODE",
                        "node_data": {
                            "id": "",
                            "name": "Use PostgreSQL for episodic log",
                            "labels": ["ArchitecturalDecision"],
                            "properties": {"status": "accepted"},
                        },
                        "reasoning": "New decision without explicit ID",
                    }
                ],
            }
        ]
    )

    first = parse_reflection_response(raw, [ep])
    second = parse_reflection_response(raw, [ep])
    expected_id = derive_decision_id(ep.event_id, 0)

    assert first[0].instructions[0].node_data is not None
    assert first[0].instructions[0].node_data.id == expected_id
    assert second[0].instructions[0].node_data.id == expected_id


@pytest.mark.asyncio
async def test_reflection_enforces_timeout():
    ep = _make_episode()

    async def slow_handler(**kwargs):
        await asyncio.sleep(0.2)
        return _text_response("[]")

    provider = AnthropicReflectionProvider(
        model="fake-model",
        api_key="fake-key",
        client=_FakeAnthropicClient(slow_handler),
        timeout_seconds=0.02,
    )

    with pytest.raises(asyncio.TimeoutError):
        await provider.reflect([ep])


def test_config_provider_opt_in_and_explicit_model():
    cfg_disabled = CortexConfig()
    assert cfg_disabled.llm_provider == "disabled"
    assert build_reflection_provider(cfg_disabled) is None

    with pytest.raises(ValidationError):
        CortexConfig(llm_provider="anthropic", llm_model="")

    with pytest.raises(ValidationError):
        CortexConfig(llm_provider="anthropic", llm_model="   ")

    cfg_enabled = CortexConfig(
        llm_provider="anthropic",
        llm_model="claude-3-5-haiku-20241022",
        llm_api_key=SecretStr("sk-ant-test-secret"),
    )
    assert "sk-ant-test-secret" not in repr(cfg_enabled)
    provider = build_reflection_provider(cfg_enabled)
    assert isinstance(provider, AnthropicReflectionProvider)


@pytest.mark.asyncio
async def test_anthropic_reflection_reports_explicit_input_output_and_cache_usage():
    ep = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000010"))
    raw = json.dumps(
        [
            {
                "event_id": str(ep.event_id),
                "instructions": [{"action": "NOOP", "target_type": "NODE", "reasoning": "ok"}],
            }
        ]
    )

    async def handler(**kwargs):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=raw)],
            usage=SimpleNamespace(
                input_tokens=120,
                output_tokens=45,
                cache_read_input_tokens=30,
                cache_creation_input_tokens=15,
            ),
        )

    provider = AnthropicReflectionProvider(
        model="claude-test-model",
        api_key="sk-ant-secret",
        client=_FakeAnthropicClient(handler),
    )

    with capture_reflection_usage() as captured:
        await provider.reflect([ep])

    assert len(captured) == 1
    obs = captured[0]
    assert obs.usage_available is True
    assert obs.provider == "anthropic"
    assert obs.model == "claude-test-model"
    assert obs.input_tokens == 120
    assert obs.output_tokens == 45
    assert obs.cache_read_input_tokens == 30
    assert obs.cache_creation_input_tokens == 15
    assert "sk-ant-secret" not in repr(obs)


@pytest.mark.asyncio
async def test_anthropic_reflection_records_usage_even_when_response_parsing_fails():
    ep = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000011"))

    async def handler(**kwargs):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="not-json")],
            usage=SimpleNamespace(
                input_tokens=80,
                output_tokens=12,
                cache_read_input_tokens=None,
                cache_creation_input_tokens=None,
            ),
        )

    provider = AnthropicReflectionProvider(
        model="claude-test-model",
        api_key="sk-ant-secret",
        client=_FakeAnthropicClient(handler),
    )

    with capture_reflection_usage() as captured:
        with pytest.raises(ReflectionValidationError):
            await provider.reflect([ep])

    assert len(captured) == 1
    obs = captured[0]
    assert obs.usage_available is True
    assert obs.input_tokens == 80
    assert obs.output_tokens == 12
    assert obs.cache_read_input_tokens == 0
    assert obs.cache_creation_input_tokens == 0


def test_extract_anthropic_usage_marks_missing_or_invalid_usage_unavailable():
    missing = extract_anthropic_usage(SimpleNamespace(content=[]), model="m")
    assert missing.usage_available is False
    assert missing.reason == "provider_usage_unavailable"

    for bad_usage in (
        SimpleNamespace(input_tokens=None, output_tokens=5),
        SimpleNamespace(input_tokens=10, output_tokens=-1),
        SimpleNamespace(input_tokens=True, output_tokens=5),
        SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=-3),
        SimpleNamespace(input_tokens=10, output_tokens=5, cache_creation_input_tokens=False),
    ):
        obs = extract_anthropic_usage(SimpleNamespace(usage=bad_usage), model="m")
        assert obs.usage_available is False
        assert obs.reason == "invalid_usage_counts"


@pytest.mark.asyncio
async def test_capture_reflection_usage_isolates_concurrent_tasks():
    ep1 = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000021"))
    ep2 = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000022"))
    ready = asyncio.Event()

    def _mk_provider(tokens_in: int, wait_first: bool):
        async def handler(**kwargs):
            if wait_first:
                ready.set()
                await asyncio.sleep(0.02)
            else:
                await ready.wait()
            ep_id = str(ep1.event_id) if wait_first else str(ep2.event_id)
            raw = json.dumps(
                [{"event_id": ep_id, "instructions": [{"action": "NOOP", "target_type": "NODE", "reasoning": "ok"}]}]
            )
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=raw)],
                usage=SimpleNamespace(
                    input_tokens=tokens_in,
                    output_tokens=1,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                ),
            )

        return AnthropicReflectionProvider(
            model="claude-test",
            api_key="k",
            client=_FakeAnthropicClient(handler),
        )

    async def run_one(provider, ep):
        with capture_reflection_usage() as captured:
            await provider.reflect([ep])
        return captured

    c1, c2 = await asyncio.gather(
        run_one(_mk_provider(11, True), ep1),
        run_one(_mk_provider(22, False), ep2),
    )
    assert [u.input_tokens for u in c1] == [11]
    assert [u.input_tokens for u in c2] == [22]


def test_reflection_prompt_and_parser_reserve_embedding_model():
    assert "embedding_model" in REFLECTION_SYSTEM_PROMPT
    ep = _make_episode(event_id=UUID("00000000-0000-0000-0000-000000000099"))

    node_payload = json.dumps(
        [
            {
                "event_id": str(ep.event_id),
                "instructions": [
                    {
                        "action": "ADD",
                        "target_type": "NODE",
                        "node_data": {
                            "id": "src/a.py",
                            "name": "a.py",
                            "labels": ["CodeEntity"],
                            "properties": {"embedding_model": "fake-model"},
                        },
                        "reasoning": "spoof node embedding_model",
                    }
                ],
            }
        ]
    )
    with pytest.raises(ReflectionValidationError, match="embedding_model"):
        parse_reflection_response(node_payload, [ep])

    rel_payload = json.dumps(
        [
            {
                "event_id": str(ep.event_id),
                "instructions": [
                    {
                        "action": "ADD",
                        "target_type": "RELATIONSHIP",
                        "relationship_data": {
                            "source_id": "src/a.py",
                            "target_id": "src/b.py",
                            "rel_type": "DEPENDS_ON",
                            "properties": {"embedding_model": "fake-model"},
                        },
                        "reasoning": "spoof relationship embedding_model",
                    }
                ],
            }
        ]
    )
    with pytest.raises(ReflectionValidationError, match="embedding_model"):
        parse_reflection_response(rel_payload, [ep])
