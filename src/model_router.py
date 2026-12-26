import asyncio
import json
import logging
import sys
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphBubbleUp

try:
    _IST = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    _IST = timezone(timedelta(hours=5, minutes=30), "IST")

logger = logging.getLogger("mrhit.router")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)

_tokenizer = None
_tokenizer_failed = False


def _get_tokenizer():
    """Lazily load and cache tiktoken's cl100k_base encoder."""
    global _tokenizer, _tokenizer_failed
    if _tokenizer is not None:
        return _tokenizer
    if _tokenizer_failed:
        return None
    try:
        import tiktoken

        _tokenizer = tiktoken.get_encoding("cl100k_base")
        return _tokenizer
    except Exception as exc:
        _tokenizer_failed = True
        _log(f"tokenizer unavailable ({type(exc).__name__}); using approximate count")
        return None


def _log(message: str) -> None:
    ts = datetime.now(_IST).strftime("%Y-%m-%d %H:%M:%S %Z")
    logger.info("%s [router] %s", ts, message)


def _format_error(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status is not None:
        return f"{type(exc).__name__}: status={status}"
    return type(exc).__name__


def _count_text_tokens(enc, text: str) -> int:
    return len(enc.encode(text, disallowed_special=()))


def estimate_request_tokens(request: ModelRequest[Any]) -> int:
    """Estimate total input tokens for system prompt, messages, and tool schemas."""
    all_messages = list(request.messages)
    if request.system_message is not None and not any(
        isinstance(m, SystemMessage) and m is request.system_message
        for m in all_messages
    ):
        all_messages.insert(0, request.system_message)

    enc = _get_tokenizer()
    if enc is None:
        return count_tokens_approximately(all_messages, tools=request.tools or None)

    total = 3  # reply priming overhead
    if request.tools:
        for tool in request.tools:
            schema = tool if isinstance(tool, dict) else convert_to_openai_tool(tool)
            total += _count_text_tokens(enc, json.dumps(schema, default=str))

    for message in all_messages:
        total += 4  # per-message framing overhead
        role = getattr(message, "type", "")
        if role:
            total += _count_text_tokens(enc, role)
        name = getattr(message, "name", None)
        if name:
            total += _count_text_tokens(enc, name)

        content = message.content
        if isinstance(content, str):
            total += _count_text_tokens(enc, content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, str):
                    total += _count_text_tokens(enc, block)
                elif isinstance(block, dict):
                    block_type = block.get("type", "")
                    if block_type in {"image", "image_url"}:
                        total += 85
                    elif block_type == "text":
                        total += _count_text_tokens(enc, str(block.get("text", "")))
                    else:
                        total += _count_text_tokens(enc, repr(block))
                else:
                    total += _count_text_tokens(enc, repr(block))
        else:
            total += _count_text_tokens(enc, repr(content))

        if (
            isinstance(message, AIMessage)
            and not isinstance(content, list)
            and message.tool_calls
        ):
            total += _count_text_tokens(
                enc, json.dumps(message.tool_calls, default=str)
            )

        if isinstance(message, ToolMessage) and message.tool_call_id:
            total += _count_text_tokens(enc, str(message.tool_call_id))

    return total


def resolve_fallback_config(
    *,
    primary_base_url: str | None,
    primary_api_key: str | None,
    fallback_base_url: str | None,
    fallback_api_key: str | None,
    fallback_model: str | None,
) -> tuple[str | None, str | None, str] | None:
    """Validate and resolve fallback provider credentials, or None if disabled."""
    if not any([fallback_base_url, fallback_api_key, fallback_model]):
        return None

    if not fallback_model:
        raise ValueError(
            "FALLBACK_MODEL is required when FALLBACK_BASE_URL or FALLBACK_API_KEY is set."
        )

    norm_primary = (primary_base_url or "").rstrip("/")
    norm_fallback = (fallback_base_url or "").rstrip("/")
    same_provider = not norm_fallback or norm_fallback == norm_primary

    resolved_base_url = fallback_base_url if fallback_base_url else primary_base_url
    if same_provider:
        resolved_api_key = fallback_api_key if fallback_api_key else primary_api_key
    else:
        if not fallback_api_key:
            raise ValueError(
                "FALLBACK_API_KEY is required when FALLBACK_BASE_URL differs from BASE_URL."
            )
        resolved_api_key = fallback_api_key

    return resolved_base_url, resolved_api_key, fallback_model


class ModelRouterMiddleware(AgentMiddleware):
    """Route calls to primary by default, switching to fallback on context limit or error.

    Routing is evaluated statelessly per model call so traffic automatically returns
    to the primary provider as soon as input tokens drop back within the limit.
    """

    def __init__(
        self,
        *,
        fallback_model: BaseChatModel | None,
        max_primary_input_tokens: int = 7800,
        primary_name: str = "primary",
        fallback_name: str | None = None,
    ) -> None:
        super().__init__()
        self.fallback_model = fallback_model
        self.max_primary_input_tokens = max_primary_input_tokens
        self.primary_name = primary_name
        self.fallback_name = fallback_name or "fallback"

    def _should_use_fallback(self, request: ModelRequest[Any]) -> tuple[bool, int]:
        tokens = estimate_request_tokens(request)
        return tokens > self.max_primary_input_tokens, tokens

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | AIMessage:
        if self.fallback_model is None:
            return handler(request)

        use_fallback, tokens = self._should_use_fallback(request)
        if use_fallback:
            _log(
                f"fallback ({self.fallback_name}) tokens={tokens}>{self.max_primary_input_tokens}"
            )
            return handler(request.override(model=self.fallback_model))

        _log(
            f"primary ({self.primary_name}) tokens={tokens}/{self.max_primary_input_tokens}"
        )
        try:
            return handler(request)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            _log(
                f"primary ({self.primary_name}) failed ({_format_error(exc)}) "
                f"-> fallback ({self.fallback_name})"
            )
            return handler(request.override(model=self.fallback_model))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | AIMessage:
        if self.fallback_model is None:
            return await handler(request)

        use_fallback, tokens = self._should_use_fallback(request)
        if use_fallback:
            _log(
                f"fallback ({self.fallback_name}) tokens={tokens}>{self.max_primary_input_tokens}"
            )
            return await handler(request.override(model=self.fallback_model))

        _log(
            f"primary ({self.primary_name}) tokens={tokens}/{self.max_primary_input_tokens}"
        )
        try:
            return await handler(request)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            _log(
                f"primary ({self.primary_name}) failed ({_format_error(exc)}) "
                f"-> fallback ({self.fallback_name})"
            )
            return await handler(request.override(model=self.fallback_model))


def build_routed_model(
    *,
    primary_base_url: str | None,
    primary_api_key: str | None,
    primary_model: str | None,
    fallback_base_url: str | None = None,
    fallback_api_key: str | None = None,
    fallback_model: str | None = None,
    max_primary_input_tokens: int = 7800,
    temperature: float = 0.2,
    max_tokens: int = 500,
) -> tuple[ChatOpenAI, ModelRouterMiddleware]:
    """Build primary ChatOpenAI model and its ModelRouterMiddleware."""
    fallback_cfg = resolve_fallback_config(
        primary_base_url=primary_base_url,
        primary_api_key=primary_api_key,
        fallback_base_url=fallback_base_url,
        fallback_api_key=fallback_api_key,
        fallback_model=fallback_model,
    )

    primary = ChatOpenAI(
        base_url=primary_base_url,
        api_key=primary_api_key,
        model=primary_model,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=0 if fallback_cfg is not None else 2,
        timeout=30.0 if fallback_cfg is not None else 45.0,
    )

    fallback = None
    fallback_name = None
    if fallback_cfg is not None:
        fb_base_url, fb_api_key, fb_model = fallback_cfg
        fallback = ChatOpenAI(
            base_url=fb_base_url,
            api_key=fb_api_key,
            model=fb_model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=2,
            timeout=45.0,
        )
        fallback_name = fb_model

    router = ModelRouterMiddleware(
        fallback_model=fallback,
        max_primary_input_tokens=max_primary_input_tokens,
        primary_name=primary_model or "primary",
        fallback_name=fallback_name,
    )
    return primary, router
