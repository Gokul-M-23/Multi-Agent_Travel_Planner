import asyncio
import json
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from openai import AsyncOpenAI

EventCallback = Callable[[Dict[str, Any]], Awaitable[None]]
ToolHandler = Callable[..., Awaitable[Any]]


def _to_openai_tool(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Convert tool schema to OpenAI/NVIDIA NIM function-calling format."""
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["input_schema"],
        },
    }


class Agent:
    def __init__(
        self,
        name: str,
        system_prompt: str,
        tools: List[Dict[str, Any]],
        tool_handlers: Dict[str, ToolHandler],
        max_steps: int = 8,
        model: Optional[str] = None,
        on_event: Optional[EventCallback] = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = [_to_openai_tool(t) for t in tools]
        self.tool_handlers = tool_handlers
        self.max_steps = max_steps
        self.model = model or os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
        self.on_event = on_event
        self.client = AsyncOpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.environ.get("NVIDIA_API_KEY"),
        )

    async def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        if self.on_event:
            await self.on_event({"agent": self.name, "type": event_type, **data})

    async def _execute_tool(self, tool_call: Any) -> Dict[str, Any]:
        tool_name = tool_call.function.name
        raw_args = tool_call.function.arguments or "{}"
        try:
            tool_input = json.loads(raw_args)
        except json.JSONDecodeError:
            tool_input = {}

        await self._emit("tool_call", {"tool": tool_name, "input": tool_input})

        handler = self.tool_handlers.get(tool_name)
        if not handler:
            result = {"error": f"Unknown tool '{tool_name}' for agent '{self.name}'."}
        else:
            try:
                result = await handler(**tool_input)
            except Exception as exc:
                result = {"error": str(exc)}

        await self._emit("tool_result", {"tool": tool_name, "output": result})

        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result),
        }

    async def run(self, user_message: str) -> str:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]
        await self._emit("start", {"message": user_message})

        for step in range(1, self.max_steps + 1):
            await self._emit("step", {"step": step, "max_steps": self.max_steps})

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools if self.tools else None,
                tool_choice="auto" if self.tools else None,
                max_tokens=2048,
                temperature=0.2,
            )

            msg = response.choices[0].message
            text = (msg.content or "").strip()
            if text:
                await self._emit("thought", {"step": step, "text": text})

            assistant_msg: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)

            if msg.tool_calls:
                # Execute all tool calls in this step in parallel
                tool_results = await asyncio.gather(
                    *(self._execute_tool(tc) for tc in msg.tool_calls)
                )
                messages.extend(tool_results)
                continue

            await self._emit("done", {"step": step, "text": text})
            return text

        guardrail_msg = f"[{self.name}] Stopped: reached MAX_STEPS ({self.max_steps}) guardrail."
        await self._emit("error", {"text": guardrail_msg})
        return guardrail_msg


def agent_as_tool(
    agent: Agent,
    tool_name: str,
    description: str,
) -> Tuple[Dict[str, Any], ToolHandler]:
    """Wraps an Agent instance as a callable tool for a Supervisor agent."""
    schema = {
        "name": tool_name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear instructions and constraints for the specialist agent.",
                }
            },
            "required": ["task"],
        },
    }

    async def handler(task: str) -> Dict[str, Any]:
        result = await agent.run(task)
        return {"agent": agent.name, "response": result}

    return schema, handler