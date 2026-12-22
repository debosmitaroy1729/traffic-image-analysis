"""Reusable VLM client over OpenRouter.

One class, specialised by its `role` (a system prompt) + model. Reuse it for
any vision/text job: plate reading, scene classification, the agent, etc.
"""

import base64
import json
import os

import cv2
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")

FALLBACKS = [
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "nex-agi/nex-n2-pro:free",
    "openrouter/free",
]


def _to_data_url(image_bgr):
    ok, buf = cv2.imencode(".jpg", image_bgr)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _parse_json(text):
    t = text.strip().strip("`")
    a, b = t.find("{"), t.rfind("}")
    if a == -1 or b == -1:
        return {}
    try:
        return json.loads(t[a:b + 1])
    except json.JSONDecodeError:
        return {}


class VLMClient:
    def __init__(self, role="", model=DEFAULT_MODEL, temperature=0.0, api_key=None):
        self.role = role          # system prompt that defines what this client does
        self.model = model
        self.temperature = temperature
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set (add it to .env)")
        self.client = OpenAI(base_url=BASE_URL, api_key=key)

    def ask(self, prompt, image=None):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.append({"type": "image_url",
                            "image_url": {"url": _to_data_url(image)}})
        messages = []
        if self.role:
            messages.append({"role": "system", "content": self.role})
        messages.append({"role": "user", "content": content})

        models = [self.model] + [m for m in FALLBACKS if m != self.model]
        last = None
        for model in models:
            try:
                resp = self.client.chat.completions.create(
                    model=model, messages=messages, temperature=self.temperature)
                if resp and resp.choices and resp.choices[0].message.content:
                    return resp.choices[0].message.content
                last = "empty response"
            except Exception as e:  # rate limit, provider error, etc.
                last = e
        raise RuntimeError(f"all VLM models failed: {last}")

    def ask_json(self, prompt, image=None):
        return _parse_json(self.ask(prompt, image))
