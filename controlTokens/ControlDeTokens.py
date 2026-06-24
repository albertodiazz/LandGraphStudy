"""LangGraph MCP agent with explicit tool-calling loop."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mistralai import ChatMistralAI

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime

from typing_extensions import NotRequired, TypedDict

from httpx import HTTPStatusError, RequestError

import asyncio
import time
from collections import deque
from typing import Deque

# ---------------------------------------------------------------------
# LLM configuration
# ---------------------------------------------------------------------

rate_limiters = InMemoryRateLimiter(
    requests_per_second=0.6,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)

llm = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0,
    max_retries=2,
    rate_limiter=rate_limiters,
)


# ---------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------

SYSTEM_PROMPT = """
Eres un agente conectado a Penpot mediante MCP.

Cuando el usuario pida crear, modificar o inspeccionar diseño:
- Usa las herramientas disponibles.
- Si necesitas entender la API de Penpot, usa high_level_overview.
- Si necesitas detalles técnicos, usa penpot_api_info.
- Para crear o modificar elementos en la página actual, usa execute_code.
- No digas que hiciste un cambio si no ejecutaste una herramienta correctamente.
- No borres elementos existentes salvo que el usuario lo pida explícitamente.
"""


# ---------------------------------------------------------------------
# State schemas
# ---------------------------------------------------------------------

class Context(TypedDict):
    """Context parameters for the agent."""


class InputState(TypedDict):
    """Input expected when invoking the graph."""

    changeme: str


class OutputState(TypedDict):
    """Output returned by the graph."""

    response: str | None


class OverallState(MessagesState, total=False):
    changeme: NotRequired[str]
    response: NotRequired[str | None]

    # Debug / observabilidad de tokens
    input_tokens: NotRequired[int]
    output_tokens: NotRequired[int]
    total_tokens: NotRequired[int]
    token_window_used: NotRequired[int]
    token_gate_waited: NotRequired[bool]
    last_user_input: NotRequired[str | None]


# ---------------------------------------------------------------------
# Preparamos el input
# ---------------------------------------------------------------------
async def prepare_input(
    state: OverallState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """
    Ensures every new graph invocation adds the user's input as a HumanMessage.

    This prevents sending a message history ending in AIMessage to Mistral.
    """

    user_input = state.get("changeme")

    if not user_input:
        return {}

    last_user_input = state.get("last_user_input")

    # Evita agregar el mismo input varias veces dentro del mismo estado.
    if user_input == last_user_input:
        return {}

    return {
        "messages": [HumanMessage(content=user_input)],
        "last_user_input": user_input,
        "response": None,
    }

# ---------------------------------------------------------------------
# Gate de tokens
# ---------------------------------------------------------------------

MISTRAL_TOKENS_PER_MINUTE = int(
    os.getenv("MISTRAL_TOKENS_PER_MINUTE", "24000")
)

TOKEN_WINDOW_SECONDS = 60


class TokenWindowLimiter:
    """
    Simple in-memory token limiter.

    Sirve para un solo proceso Python.
    Si tienes varios workers, usa Redis o una DB compartida.
    """

    def __init__(self, max_tokens: int, window_seconds: int = 60):
        self.max_tokens = max_tokens
        self.window_seconds = window_seconds
        self.events: Deque[tuple[float, int]] = deque()
        self.lock = asyncio.Lock()

    def _prune(self, now: float) -> None:
        while self.events and now - self.events[0][0] >= self.window_seconds:
            self.events.popleft()

    def _used_tokens(self, now: float) -> int:
        self._prune(now)
        return sum(tokens for _, tokens in self.events)

    async def record(self, tokens: int) -> int:
        """
        Registra tokens reales consumidos después de una llamada al LLM.
        """

        if tokens <= 0:
            return 0

        async with self.lock:
            now = time.monotonic()
            self._prune(now)
            self.events.append((now, tokens))
            return self._used_tokens(now)

    async def wait_if_needed(self, estimated_next_tokens: int = 0) -> tuple[int, bool]:
        """
        Espera si la ventana actual ya está llena o si la siguiente llamada
        probablemente superaría el límite.
        """

        waited = False

        while True:
            async with self.lock:
                now = time.monotonic()
                used = self._used_tokens(now)

                if used + estimated_next_tokens <= self.max_tokens:
                    return used, waited

                if not self.events:
                    return used, waited

                oldest_timestamp = self.events[0][0]
                seconds_until_free = self.window_seconds - (now - oldest_timestamp)

            waited = True
            await asyncio.sleep(max(seconds_until_free, 1))


token_limiter = TokenWindowLimiter(
    max_tokens=MISTRAL_TOKENS_PER_MINUTE,
    window_seconds=TOKEN_WINDOW_SECONDS,
)

def estimate_message_tokens(messages: list[Any]) -> int:
    """
    Estimación simple:
    ~4 caracteres por token.

    Para precisión real necesitarías tokenizer específico del modelo.
    """

    total_chars = 0

    for message in messages:
        content = getattr(message, "content", "")
        total_chars += len(str(content))

    return max(total_chars // 4, 1)

# ---------------------------------------------------------------------
# MCP tools cache
# ---------------------------------------------------------------------

_mcp_client: MultiServerMCPClient | None = None
_tools: list[Any] | None = None
_tools_by_name: dict[str, Any] = {}


async def get_mcp_tools() -> list[Any]:
    """Load MCP tools once and reuse them across graph executions."""

    global _mcp_client, _tools, _tools_by_name

    if _tools is not None:
        return _tools

    penpot_mcp_url = os.getenv("PENPOT_MCP_KEY")

    if not penpot_mcp_url:
        raise RuntimeError(
            "Missing PENPOT_MCP_KEY environment variable. "
            "It should contain the Penpot MCP server URL."
        )

    _mcp_client = MultiServerMCPClient(
        {
            "penpot": {
                "transport": "http",
                "url": penpot_mcp_url,
            }
        }
    )

    _tools = await _mcp_client.get_tools()
    _tools_by_name = {tool.name: tool for tool in _tools}

    return _tools


def stringify_tool_result(observation: Any) -> str:
    """Convert tool output into a valid ToolMessage content string."""

    if isinstance(observation, str):
        return observation

    return json.dumps(
        observation,
        ensure_ascii=False,
        default=str,
    )


# ---------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------

async def llm_call(
    state: OverallState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """
    LLM decides whether to call a tool or answer directly.
    """

    try:
        tools = await get_mcp_tools()
        llm_with_tools = llm.bind_tools(tools)

        existing_messages = state.get("messages", [])

        if not existing_messages:
            error_message = "No hay mensajes para enviar al modelo."

            return {
                "messages": [AIMessage(content=error_message)],
                "response": error_message,
            }

        last_message = existing_messages[-1]

        # Defensa extra para Mistral:
        # no llamar al modelo si el último mensaje es assistant.
        if isinstance(last_message, AIMessage):
            error_message = (
                "No puedo volver a llamar al modelo porque el historial termina "
                "con un mensaje del asistente. Debe agregarse un nuevo mensaje "
                "del usuario o una respuesta de herramienta antes de invocar Mistral."
            )

            return {
                "response": error_message,
            }

        messages_for_llm = [
            SystemMessage(content=SYSTEM_PROMPT),
            *existing_messages,
        ]

        ai_message = await llm_with_tools.ainvoke(messages_for_llm)

        updates: Dict[str, Any] = {
            "messages": [ai_message],
        }

        if not getattr(ai_message, "tool_calls", None):
            updates["response"] = ai_message.content

        return updates

    except HTTPStatusError as exc:
        status_code = exc.response.status_code if exc.response else None

        if status_code == 429:
            error_message = (
                "No pude completar la solicitud porque Mistral devolvió un error 429 "
                "por límite de uso o demasiadas solicitudes."
            )
        elif status_code == 400:
            error_message = (
                "No pude completar la solicitud porque Mistral rechazó el orden de "
                "mensajes. Revisa que el historial no termine con un mensaje assistant."
            )
        else:
            error_message = (
                f"No pude completar la solicitud porque Mistral devolvió un error HTTP "
                f"{status_code or 'desconocido'}."
            )

        return {
            "messages": [AIMessage(content=error_message)],
            "response": error_message,
        }

    except Exception as exc:
        error_message = (
            "No pude completar la solicitud por un error inesperado durante la llamada "
            f"al modelo: {exc!r}"
        )

        return {
            "messages": [AIMessage(content=error_message)],
            "response": error_message,
        }


async def tool_node(
    state: OverallState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """
    Executes tool calls requested by the LLM.
    """

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])

    result = []

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]

        tool = _tools_by_name.get(tool_name)

        if tool is None:
            observation = f"Tool not found: {tool_name}"
        else:
            try:
                observation = await tool.ainvoke(tool_args)
            except Exception as exc:
                observation = f"Error executing tool {tool_name}: {exc!r}"

        result.append(
            ToolMessage(
                content=stringify_tool_result(observation),
                tool_call_id=tool_call_id,
            )
        )

    return {"messages": result}


async def token_gate(
    state: OverallState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """
    Checks current token consumption before calling the LLM.

    If the token window is full, waits until the 60-second window frees capacity.
    """

    messages = state.get("messages", [])

    estimated_prompt_tokens = estimate_message_tokens(messages)

    # Reserva aproximada para la respuesta del modelo.
    # Puedes ajustar este número según tu caso.
    estimated_completion_tokens = 1000

    estimated_next_tokens = estimated_prompt_tokens + estimated_completion_tokens

    used, waited = await token_limiter.wait_if_needed(
        estimated_next_tokens=estimated_next_tokens
    )

    return {
        "token_window_used": used,
        "token_gate_waited": waited,
    }

def extract_usage_from_ai_message(ai_message: Any) -> dict[str, int]:
    """
    Extracts token usage from LangChain AIMessage.

    ChatMistralAI usually exposes usage_metadata:
    {
        "input_tokens": int,
        "output_tokens": int,
        "total_tokens": int
    }
    """

    usage = getattr(ai_message, "usage_metadata", None) or {}

    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or 0)

    # Fallback por si viniera en response_metadata.token_usage
    if total_tokens == 0:
        response_metadata = getattr(ai_message, "response_metadata", {}) or {}
        token_usage = response_metadata.get("token_usage", {}) or {}

        input_tokens = int(token_usage.get("prompt_tokens") or input_tokens)
        output_tokens = int(token_usage.get("completion_tokens") or output_tokens)
        total_tokens = int(token_usage.get("total_tokens") or total_tokens)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


async def token_accounting(
    state: OverallState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """
    Records real token consumption after an LLM call.
    """

    last_message = state["messages"][-1]
    usage = extract_usage_from_ai_message(last_message)

    total_tokens = usage["total_tokens"]

    window_used = await token_limiter.record(total_tokens)

    previous_input = state.get("input_tokens", 0)
    previous_output = state.get("output_tokens", 0)
    previous_total = state.get("total_tokens", 0)

    return {
        "input_tokens": previous_input + usage["input_tokens"],
        "output_tokens": previous_output + usage["output_tokens"],
        "total_tokens": previous_total + usage["total_tokens"],
        "token_window_used": window_used,
    }

# ---------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------

def should_continue(state: OverallState) -> Literal["tool_node", "__end__"]:
    """
    Decide whether to execute tools or finish.
    """

    messages = state["messages"]
    last_message = messages[-1]

    if getattr(last_message, "tool_calls", None):
        return "tool_node"

    return END


# ---------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------

agent_builder = StateGraph(
    OverallState,
    context_schema=Context,
    input_schema=InputState,
    output_schema=OutputState,
)

agent_builder.add_node("prepare_input", prepare_input)
agent_builder.add_node("token_gate", token_gate)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("token_accounting", token_accounting)
agent_builder.add_node("tool_node", tool_node)

agent_builder.add_edge(START, "prepare_input")
agent_builder.add_edge("prepare_input", "token_gate")
agent_builder.add_edge("token_gate", "llm_call")
agent_builder.add_edge("llm_call", "token_accounting")

agent_builder.add_conditional_edges(
    "token_accounting",
    should_continue,
    ["tool_node", END],
)

agent_builder.add_edge("tool_node", "token_gate")

graph = agent_builder.compile(name="New Graph")
