"""End-to-end test of the REAL agent (AgentRunner) on an internet image.

Two phases so we don't waste agent/VLM calls on junk images:
  1. Gather many candidate traffic photos from Wikimedia Commons, then run ONLY
     the YOLO detector on each to find one that actually contains a two-wheeler
     + a person (a real rider scene).
  2. Run the full ReAct agent on that image and print every thought/action/obs
     + the violations, plates, laws and evidence records it produced.

Exercises the full toolchain: perceive -> helmet -> triple -> seatbelt ->
plate -> law -> evidence.
"""

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tva.api.agent_runner import AgentRunner
from tva.api.service import Analyzer
from tva.pipeline.store import EvidenceStore

HDRS = {"User-Agent": "Mozilla/5.0 (verdict-test)"}
# keyword searches (n results each); we YOLO-filter the lot for real riders.
SEARCHES = ["motorcyclist without helmet", "motorcycle rider street",
            "three people on motorcycle", "scooter traffic asia",
            "motorbike traffic", "motorcycle taxi"]
FALLBACK = "https://ultralytics.com/images/bus.jpg"
TWO = {"motorcycle", "bicycle"}


def _get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HDRS),
                                  timeout=25).read()


def _commons_search(term, n=15):
    api = ("https://commons.wikimedia.org/w/api.php?action=query&format=json"
           "&generator=search&gsrnamespace=6&gsrlimit=%d&gsrsearch=%s"
           "&prop=imageinfo&iiprop=url&iiurlwidth=1280" % (n, urllib.parse.quote(term)))
    pages = json.loads(_get(api)).get("query", {}).get("pages", {})
    out = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        u = ii.get("thumburl") or ii.get("url")
        if u and u.lower().rsplit("?", 1)[0].endswith((".jpg", ".jpeg", ".png")):
            out.append(u)
    return out


def gather():
    urls, seen = [], set()
    for term in SEARCHES:
        try:
            for u in _commons_search(term):
                if u not in seen:
                    seen.add(u)
                    urls.append(u)
        except Exception as e:
            print(f"  search failed ({term}): {e}")
    urls.append(FALLBACK)
    return urls


def pick_rider_scene(detector, urls):
    """First image with a two-wheeler AND a person wins (a real rider scene)."""
    print(f"\n=== scanning {len(urls)} candidates with YOLO ===")
    fallback = None
    for u in urls:
        try:
            img = cv2.imdecode(np.frombuffer(_get(u), np.uint8), cv2.IMREAD_COLOR)
            if img is None or not img.size:
                continue
            names = [d.cls_name for d in detector.detect(img)]
            two = any(n in TWO for n in names)
            person = "person" in names
            tag = "RIDER!" if (two and person) else ("two-wheeler" if two else "    ")
            print(f"  [{tag:10s}] {sorted(set(names)) or 'nothing'}  "
                  f"<- {u.rsplit('/', 1)[-1][:46]}")
            if fallback is None and names:
                fallback = (u, img)
            if two and person:
                return u, img
        except Exception as e:
            print(f"  failed: {e}")
    if fallback:
        print("  (no rider scene found; using first non-empty image)")
        return fallback
    raise SystemExit("could not download any usable image")


def main():
    store = EvidenceStore()
    analyzer = Analyzer(store=store)        # loads detector/pose/helmet/plate
    runner = AgentRunner(store=store, analyzer=analyzer)

    url, img = pick_rider_scene(analyzer.detector, gather())
    Path("outputs").mkdir(exist_ok=True)
    cv2.imwrite("outputs/_test_input.jpg", img)
    print(f"\nselected: {url}  ({img.shape[1]}x{img.shape[0]})")

    print("\n=== AGENT TOOL ROSTER ===")
    for t in runner._tools():
        print(f"  - {t.name:20s} {t.description}")

    print("\n=== AGENT REASONING (live) ===")
    result = None
    for ev in runner.stream(img):
        et = ev.get("type")
        if et == "step":
            print(f"  THOUGHT: {ev.get('thought','')}")
            print(f"  ACTION : {ev.get('action','')}")
        elif et == "observation":
            print(f"     OBS : {ev.get('observation','')}")
        elif et == "finalize":
            print(f"  FINAL  : {ev.get('result','')}")
        elif et == "error":
            print(f"  !! ERROR EVENT: {ev.get('message','')}")
        elif et == "result":
            result = ev
        else:
            print(f"  ?? {et}: {ev}")

    print("\n=== RESULT ===")
    if result:
        print("scene   :", result.get("scene"))
        print("counts  :", result.get("counts"))
        print("violations:")
        for v in result.get("violations", []):
            print(f"   - {v['type']} (conf {v['confidence']}) {v['note']}")
        if not result.get("violations"):
            print("   (none)")
        print("plates  :", [p["text"] for p in result.get("plates", [])])
        print("laws    :", len(result.get("laws", [])), "cited")
        print("records :", result.get("records"))
    print("\ninput saved -> outputs/_test_input.jpg")


if __name__ == "__main__":
    main()
