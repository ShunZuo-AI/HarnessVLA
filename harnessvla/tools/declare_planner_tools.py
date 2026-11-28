# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义 Tool/ToolResult 和 @tool 装饰器，从函数签名生成工具声明及 JSON 参数 schema。"""

from __future__ import annotations
import inspect
import json
import sys
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import wraps
from types import SimpleNamespace
from typing import Annotated, Any, Generic, Literal, ParamSpec, get_type_hints
from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic.json_schema import GenerateJsonSchema
from pydantic_ai import Tool as PydanticTool
from pydantic_core import core_schema

ParamsT = ParamSpec("ParamsT")
MAX_TOOL_TEXT_BYTES = 60000


@dataclass
class ToolResult:
    """保存工具数据和 PNG 图像，错误放在 error 字段。"""

    data: dict[str, Any] = field(default_factory=dict)
    images: list[bytes] = field(default_factory=list)

    @property
    def is_error(self) -> bool:
        return self.data.get("error") is not None

    def to_dict(self) -> dict[str, Any]:
        """返回公开 JSON 数据的浅拷贝。"""
        return dict(self.data)

    def to_text(self) -> str:
        """将工具结果编码为文本，保留内部完整数据。"""
        # ASCII output makes character counts equal to UTF-8 byte counts.
        text = json.dumps(self.to_dict(), indent=2, allow_nan=False, ensure_ascii=True, default=str)
        if len(text) <= MAX_TOOL_TEXT_BYTES:
            return text
        suffix = "\n[truncated]"
        return text[: MAX_TOOL_TEXT_BYTES - len(suffix)] + suffix


def tool_error(code: str, message: str, **details: Any) -> ToolResult:
    """构造包含错误码、说明和详情的工具错误。"""
    return ToolResult(data={"error": {"code": code, "message": message, **details}, "success": False})


class ToolJsonSchema(GenerateJsonSchema):
    """生成工具参数结构，不暴露 Python 元数据或隐式默认值。"""

    def field_title_should_be_set(self, schema: Any) -> bool:
        return False

    def model_schema(self, schema: core_schema.ModelSchema) -> dict[str, Any]:
        result = super().model_schema(schema)
        result.pop("title", None)
        if "additionalProperties" not in (schema["cls"].model_config.get("json_schema_extra") or {}):
            result.pop("additionalProperties", None)
        return result

    def default_schema(self, schema: core_schema.WithDefaultSchema) -> dict[str, Any]:
        return self.generate_inner(schema["schema"])

    def dict_schema(self, schema: core_schema.DictSchema) -> dict[str, Any]:
        result = super().dict_schema(schema)
        if result.get("additionalProperties") is True:
            result.pop("additionalProperties")
        return result

    def union_schema(self, schema: core_schema.UnionSchema) -> dict[str, Any]:
        result = super().union_schema(schema)
        choices = result.get("anyOf", [])
        if choices and all(set(choice) == {"type"} for choice in choices):
            return {"type": [choice["type"] for choice in choices]}
        return result

    def nullable_schema(self, schema: core_schema.NullableSchema) -> dict[str, Any]:
        inner = self.generate_inner(schema["schema"])
        if isinstance(inner.get("type"), str) and not any(key in inner for key in ("enum", "const", "allOf", "anyOf", "oneOf", "not")):
            inner["type"] = [inner["type"], "null"]
            return inner
        return {"anyOf": [inner, {"type": "null"}]}


@dataclass(frozen=True)
class Tool(Generic[ParamsT]):
    """保存可调用工具、参数校验模型和处理函数。"""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[ParamsT, ToolResult]
    _input_schema: dict[str, Any]
    readonly: bool = False
    preserve_result: bool = False
    _unbound_method: bool = False
    action_source: Literal["tool_computed", "direct"] = "tool_computed"

    @property
    def input_schema(self) -> dict[str, Any]:
        """返回与工具参数校验一致的 JSON Schema。"""
        return deepcopy(self._input_schema)

    def with_handler(self, handler: Callable[..., ToolResult]) -> Tool:
        """绑定资源或执行保护，不改变工具声明。"""
        return replace(self, handler=handler, _unbound_method=False)

    def __get__(self, instance: Any, owner: type | None = None) -> Tool:
        if instance is None:
            return self
        return replace(self, handler=self.handler.__get__(instance, owner), _unbound_method=False)

    def __call__(self, *args: ParamsT.args, **kwargs: ParamsT.kwargs) -> ToolResult:
        return self.handler(*args, **kwargs)


def tool(
    function: Callable[ParamsT, ToolResult] | None = None,
    /,
    *,
    name: str | None = None,
    readonly: bool = False,
    exclude: tuple[str, ...] = (),
    json_schema_extra: dict[str, Any] | None = None,
) -> Any:
    """从带类型的函数或实例方法声明工具。"""
    namespace = dict(sys._getframe(1).f_locals)
    if function is None:
        return lambda handler: declare_tool(handler, exclude, namespace, tool_name=name, readonly=readonly, json_schema_extra=json_schema_extra)
    return declare_tool(function, exclude, namespace, tool_name=name, readonly=readonly, json_schema_extra=json_schema_extra)


def declare_tool(
    function: Callable, exclude: tuple[str, ...], namespace: dict, *, tool_name: str | None, readonly: bool, json_schema_extra: dict[str, Any] | None
) -> Tool:
    parameters = dict(inspect.signature(function).parameters)
    unbound_method = next(iter(parameters), None) == "self"
    if unbound_method:
        parameters.pop("self")
    for name in exclude:
        parameters.pop(name)
    for name, parameter in parameters.items():
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            raise TypeError(f"Tool parameter {name!r} must accept a keyword argument")
        if parameter.annotation is inspect.Parameter.empty:
            raise TypeError(f"Tool parameter {name!r} needs a type annotation")

    # Resolve only public inputs: return annotations may refer to optional imports.
    annotations = get_type_hints(
        SimpleNamespace(__annotations__={name: p.annotation for name, p in parameters.items()}),
        globalns=function.__globals__,
        localns=namespace,
        include_extras=True,
    )
    # Pydantic AI sees only model inputs, with resolved annotations. The original
    # handler keeps its resource parameters, binding, and return annotation.

    @wraps(function)
    def schema_function(**kwargs: Any) -> ToolResult:
        return function(**kwargs)

    schema_function.__annotations__ = annotations
    schema_function.__signature__ = inspect.Signature(parameters=[parameter.replace(annotation=annotations[name]) for name, parameter in parameters.items()])
    definition = PydanticTool(schema_function, name=tool_name, takes_ctx=False, docstring_format="google", schema_generator=ToolJsonSchema).tool_def
    input_schema = definition.parameters_json_schema
    input_schema.pop("additionalProperties", None)
    input_schema.update(json_schema_extra or {})
    schema_fields: dict[str, Any] = {}
    for name, parameter in parameters.items():
        annotation = annotations[name]
        description = input_schema["properties"][name].get("description")
        if description is not None:
            annotation = Annotated[annotation, Field(description=description)]
        default = ... if parameter.default is inspect.Parameter.empty else parameter.default
        schema_fields[name] = (annotation, default)
    return Tool(
        name=definition.name,
        description=definition.description or "",
        args_schema=create_model(
            f"{function.__name__}Parameters",
            __module__=function.__module__,
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra=json_schema_extra),
            **schema_fields,
        ),
        handler=function,
        _input_schema=input_schema,
        readonly=readonly,
        _unbound_method=unbound_method,
    )


def iter_tools(*owners: Any) -> Iterator[Tool]:
    """按定义顺序收集模块、类或实例中的工具。"""
    for owner in owners:
        cls = owner if isinstance(owner, type) else type(owner)
        members: dict[str, Any] = {}
        for base in reversed(cls.__mro__):
            members.update(vars(base))
        if not isinstance(owner, type):
            members.update(getattr(owner, "__dict__", {}))
        for attribute, value in members.items():
            if isinstance(value, Tool):
                yield getattr(owner, attribute)
