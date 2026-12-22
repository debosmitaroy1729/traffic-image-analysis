"""Runs the ReAct agent on an uploaded image and STREAMS its steps, so the UI
shows the agentic reasoning live. Reuses the Analyzer's already-loaded models."""

import base64
import time

import cv2

from tva.agent.react import ROLE, ReActAgent
from tva.agent.tools import (CheckHelmet, CheckPhone, CheckSeatbelt,
                             CheckTripleRiding, Context, GenerateEvidence,
                             LookupRule, Perceive, ReadPlates)
from tva.models.sam3 import SAM3Counter
from tva.models.vlm import VLMClient
from tva.rules.retriever import RuleStore
from tva.violations.helmet import HELMET_ROLE
from tva.violations.phone import PHONE_ROLE
from tva.violations.seatbelt import SEATBELT_ROLE

GOAL = ("Analyze this traffic image: detect road users, check for violations "
        "(helmet, triple riding, seat-belt, mobile-phone use), read license "
        "plates, cite the applicable traffic law, and produce evidence.")


class AgentRunner:
    def __init__(self, store, analyzer):
        self.store = store
        self.analyzer = analyzer        # reuse its detector/pose/helmet/plate
        self.sam = SAM3Counter()        # fal API (no local model)
        self.rules = RuleStore()
        self.helmet_vlm = VLMClient(role=HELMET_ROLE)       # robust per-rider helmet
        self.seatbelt_vlm = VLMClient(role=SEATBELT_ROLE)   # per-occupant seat-belt
        self.phone_vlm = VLMClient(role=PHONE_ROLE)         # phone use (driver/rider)

    def _tools(self):
        a = self.analyzer
        return [Perceive(a.detector, a.pose), CheckHelmet(a.helmet, self.helmet_vlm),
                CheckTripleRiding(self.sam), CheckSeatbelt(self.seatbelt_vlm),
                CheckPhone(self.phone_vlm), ReadPlates(a.plate),
                LookupRule(self.rules), GenerateEvidence(self.store)]

    def stream(self, image):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        ctx = Context(image=image, camera_id="upload", timestamp=ts)
        agent = ReActAgent(vlm=VLMClient(role=ROLE), tools=self._tools(),
                           verbose=False)
        for ev in agent.run_iter(ctx, GOAL):
            yield ev
        yield {"type": "result", **self._result(ctx)}

    def _result(self, ctx):
        img = ctx.image.copy()
        for a in ctx.actors:
            v = a.vehicle
            cv2.rectangle(img, (v.x1, v.y1), (v.x2, v.y2), (0, 140, 255), 2)
        for p in ctx.plates:
            b = p.box
            cv2.rectangle(img, (b.x1, b.y1), (b.x2, b.y2), (0, 255, 255), 2)
            if p.text:
                cv2.putText(img, p.text, (b.x1, b.y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for vv in ctx.violations:
            cv2.rectangle(img, (vv.x1, vv.y1), (vv.x2, vv.y2), (0, 0, 255), 3)
            cv2.putText(img, vv.type, (vv.x1, max(20, vv.y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", img)
        return {
            "scene": ctx.scene,
            "counts": ctx.counts,
            "violations": [{"type": v.type, "confidence": round(v.confidence, 2),
                            "note": v.note} for v in ctx.violations],
            "plates": [{"text": p.text, "conf": round(p.conf, 2)} for p in ctx.plates],
            "laws": ctx.laws,
            "records": ctx.records,
            "annotated": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
        }
