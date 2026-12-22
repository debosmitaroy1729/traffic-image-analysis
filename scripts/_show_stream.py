import json
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    e = json.loads(line)
    t = e.get("type")
    if t == "step":
        print(f"[{e['step']}] THINK: {e['thought'][:80]}  -> {e['action']}")
    elif t == "observation":
        print(f"      OBS: {e['observation'][:100]}")
    elif t == "finalize":
        print(f"  FINALIZE: {e['result'][:80]}")
    elif t == "error":
        print(f"  ERROR: {e['message'][:100]}")
    elif t == "result":
        print(f"  RESULT: scene={e['scene']} violations={len(e['violations'])} "
              f"plates={len(e['plates'])} laws={len(e['laws'])} records={e['records']}")
