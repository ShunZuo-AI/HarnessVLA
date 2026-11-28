# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证不同 SDK 的事件字段与序列化。"""

from dataclasses import dataclass
from types import SimpleNamespace
from pydantic import BaseModel, Field, RootModel
from harnessvla.planner.utils.read_sdk_fields import get_field, int_field, json_object, jsonable


def test_field_access_preserves_defaults_and_nullable_counters():
    for event in ({"tokens": None}, SimpleNamespace(tokens=None)):
        assert get_field(event, "missing", "fallback") == "fallback"
        assert get_field(event, "tokens", 99) is None
        assert int_field(event, "tokens") == 0
        assert int_field(event, "missing") == 0
    assert int_field({"tokens": "12"}, "tokens") == 12


def test_event_serialization_supports_sdk_shapes_and_binary_summaries():
    @dataclass
    class Block:
        data: bytes

    class Update(BaseModel):
        session_update: str = Field(alias="sessionUpdate")
        optional: str | None = None

    session_event = RootModel(Update(sessionUpdate="agent_message_chunk"))
    assert jsonable(session_event) == {"session_update": "agent_message_chunk"}
    assert jsonable(session_event, by_alias=True) == {"sessionUpdate": "agent_message_chunk"}
    assert jsonable({1: (Block(b"pixels"),)}) == {"1": [{"data": {"type": "bytes", "size": 6}}]}


def test_json_object_rejects_nonobjects_and_malformed_data():
    data = {"status": "success"}
    assert json_object(data) is data
    assert json_object('{"status": "success"}') == data
    for value in ("not JSON", "[]", "null", "true", None, 1):
        assert json_object(value) is None
