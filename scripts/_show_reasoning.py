import json
import sqlite3

c = sqlite3.connect("outputs/evidence.db")
q = ("select id, violation_type, plate, reasoning from violations "
     "where reasoning is not null and reasoning != '' order by id desc limit 3")
rows = c.execute(q).fetchall()
for r in rows:
    print(f"\n{r[0]} | {r[1]} | plate={r[2] or 'NONE'}")
    try:
        d = json.loads(r[3])
        for s in d.get("steps", []):
            print("   ", s)
        if d.get("laws"):
            print("    law:", d["laws"][0][:90])
    except Exception as e:
        print("   (parse error:", e, ")")

total = c.execute("select count(*) from violations where reasoning is not null and reasoning != ''").fetchone()[0]
print(f"\nrecords with agentic reasoning: {total}")
