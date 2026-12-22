"""A small ReAct agent: think -> act (tool) -> observe, repeat until finalize."""

ROLE = (
    "You are a traffic-violation analysis agent. You inspect a single traffic "
    "image by calling tools one at a time, reasoning about what you see, and "
    "stopping when you have produced evidence. Be efficient: don't run checks "
    "that the scene doesn't warrant."
)


class ReActAgent:
    def __init__(self, vlm, tools, max_steps=8, verbose=True):
        self.vlm = vlm
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self, ctx, goal):
        history = []
        for step in range(1, self.max_steps + 1):
            try:
                resp = self.vlm.ask_json(self._prompt(goal, history))
            except Exception as e:
                if self.verbose:
                    print(f"[{step}] VLM unavailable: {e}")
                return "stopped: VLM unavailable"
            thought = resp.get("thought", "")
            action = resp.get("action")
            args = resp.get("action_input", {}) or {}

            if self.verbose:
                print(f"[{step}] {thought}\n     -> {action} {args}")

            if action == "finalize":
                return resp.get("result", "")

            tool = self.tools.get(action)
            obs = tool.run(ctx, args) if tool else f"ERROR: unknown tool '{action}'"
            if self.verbose:
                print(f"     obs: {obs}")
            history.append({"action": action, "observation": obs})

        return "stopped: max steps reached"

    def run_iter(self, ctx, goal):
        """Generator version: yields an event per step so the UI can show the
        agent reasoning live."""
        history = []
        for step in range(1, self.max_steps + 1):
            try:
                resp = self.vlm.ask_json(self._prompt(goal, history))
            except Exception as e:
                yield {"type": "error", "message": f"VLM unavailable: {e}"}
                return
            thought = resp.get("thought", "")
            action = resp.get("action")
            args = resp.get("action_input", {}) or {}
            yield {"type": "step", "step": step, "thought": thought, "action": action}

            if action == "finalize":
                yield {"type": "finalize", "result": resp.get("result", "")}
                return
            tool = self.tools.get(action)
            try:
                obs = tool.run(ctx, args) if tool else f"unknown tool '{action}'"
            except Exception as e:
                obs = f"ERROR: {e}"
            yield {"type": "observation", "step": step, "action": action,
                   "observation": obs}
            history.append({"action": action, "observation": obs})
        yield {"type": "finalize", "result": "max steps reached"}

    def _prompt(self, goal, history):
        tools = "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values())
        hist = "\n".join(
            f"{i}. {h['action']} -> {h['observation']}"
            for i, h in enumerate(history, 1)) or "(nothing done yet)"
        return (
            f"Goal: {goal}\n\n"
            f"Tools:\n{tools}\n"
            "- finalize: stop and report. action_input: {\"result\": \"<summary>\"}\n\n"
            f"Done so far:\n{hist}\n\n"
            "Pick the next SINGLE step. Reply ONLY with JSON:\n"
            '{"thought": "...", "action": "<tool>", "action_input": {}}\n'
            "Rules: perceive first; only check_triple_riding if two-wheelers "
            "exist; read_plates before generate_evidence; finalize when evidence "
            "is done or there's nothing to do."
        )
