"""
Agentic orchestration: the ReAct agent decides which tools to run.

Runs the SAME full toolchain as the API's AgentRunner — perceive, helmet
(hybrid), triple riding (SAM 3), seat-belt, plate OCR, law lookup, evidence.

Run:
    .venv\\Scripts\\python.exe scripts\\run_agent.py data\\samples\\triple.jpg
"""

import argparse
from datetime import datetime

import cv2

from tva.agent.react import ROLE, ReActAgent
from tva.agent.tools import (CheckHelmet, CheckSeatbelt, CheckTripleRiding,
                             Context, GenerateEvidence, LookupRule, Perceive,
                             ReadPlates)
from tva.models.detector import YOLODetector
from tva.models.pose import PoseEstimator
from tva.models.sam3 import SAM3Counter
from tva.models.vlm import VLMClient
from tva.perception.plate import PlateReader
from tva.pipeline.store import EvidenceStore
from tva.rules.retriever import RuleStore
from tva.violations.helmet import HELMET_ROLE, HelmetChecker
from tva.violations.seatbelt import SEATBELT_ROLE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--camera", default="cam_001")
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"couldn't read image: {args.image}")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # load the heavy models once, share them with the tools
    detector = YOLODetector(conf=args.conf)
    pose = PoseEstimator(conf=args.conf)
    store = EvidenceStore()
    tools = [
        Perceive(detector, pose),
        CheckHelmet(HelmetChecker(), VLMClient(role=HELMET_ROLE)),
        CheckTripleRiding(SAM3Counter()),
        CheckSeatbelt(VLMClient(role=SEATBELT_ROLE)),
        ReadPlates(PlateReader(conf=args.conf)),
        LookupRule(RuleStore()),
        GenerateEvidence(store),
    ]

    ctx = Context(image=image, camera_id=args.camera, timestamp=ts)
    agent = ReActAgent(vlm=VLMClient(role=ROLE), tools=tools)

    print("=== agent run ===")
    result = agent.run(ctx, "Analyze this traffic image for violations, cite the "
                            "applicable traffic law, and produce evidence.")
    print("\n=== final ===")
    print(result)
    print("violations:", [(v.type, round(v.confidence, 2)) for v in ctx.violations])
    print("plates:", [p.text for p in ctx.plates])
    print(f"laws cited: {len(ctx.laws)}")
    print(f"evidence records: {len(ctx.records)} -> {ctx.records}")


if __name__ == "__main__":
    main()
