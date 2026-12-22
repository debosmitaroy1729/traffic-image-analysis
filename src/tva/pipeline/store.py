"""Evidence storage: relational metadata + object store.

SQLite stands in for Postgres (indexed, SQL-queryable, concurrent reads) and a
local objects/ dir stands in for S3/MinIO. Same shape as the real thing -> the
swap later is changing the connection (sqlite3 -> psycopg2) and the ObjectStore
implementation (filesystem -> boto3), not the call sites.
"""

import sqlite3
import threading
from pathlib import Path

import cv2

SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
  id           TEXT PRIMARY KEY,
  camera_id    TEXT, timestamp TEXT,
  vehicle      TEXT, plate TEXT, plate_conf REAL,
  violation_type TEXT, confidence REAL, note TEXT,
  route        TEXT, image_key TEXT, reasoning TEXT
);
CREATE INDEX IF NOT EXISTS ix_plate ON violations(plate);
CREATE INDEX IF NOT EXISTS ix_type  ON violations(violation_type);
CREATE INDEX IF NOT EXISTS ix_route ON violations(route);
CREATE INDEX IF NOT EXISTS ix_cam   ON violations(camera_id);
"""

CONF_AUTO, PLATE_OK = 0.7, 0.5


class LocalObjectStore:
    def __init__(self, root="outputs/objects"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key, image):
        cv2.imwrite(str(self.root / key), image)
        return self.url(key)

    def url(self, key):
        return str(self.root / key)


class EvidenceStore:
    def __init__(self, db="outputs/evidence.db", objects="outputs/objects"):
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        self.objects = LocalObjectStore(objects)
        self.conn = sqlite3.connect(db, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        try:                                # migrate older DBs
            self.conn.execute("ALTER TABLE violations ADD COLUMN reasoning TEXT")
        except sqlite3.OperationalError:
            pass
        self.conn.commit()
        self._lock = threading.Lock()      # SQLite: one writer (Postgres handles many)

    @staticmethod
    def _vehicle(note):
        return note.split("(")[-1].split(")")[0] if "(" in note else "vehicle"

    def save(self, crop, violation, camera_id, timestamp, rec_id,
             plate="", plate_conf=0.0, reasoning=""):
        url = self.objects.put(f"{rec_id}.jpg", crop)     # image -> object store
        route = ("AUTO_ISSUE" if violation.confidence >= CONF_AUTO
                 and plate and plate_conf >= PLATE_OK else "REVIEW")
        row = (rec_id, camera_id, timestamp, self._vehicle(violation.note),
               plate, plate_conf, violation.type, violation.confidence,
               violation.note, route, url, reasoning)
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO violations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)
            self.conn.commit()
        return route

    def query(self, violation=None, route=None, plate=None, camera=None, limit=100):
        clauses, params = [], []
        for col, val, op in [("violation_type", violation, "="),
                             ("route", route, "="), ("camera_id", camera, "="),
                             ("plate", plate, "LIKE")]:
            if val:
                clauses.append(f"{col} {op} ?")
                params.append(f"%{val}%" if op == "LIKE" else val)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        cur = self.conn.execute(
            "SELECT id,camera_id,timestamp,vehicle,plate,violation_type,route "
            f"FROM violations{where} ORDER BY timestamp DESC LIMIT ?", (*params, limit))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def recent(self, limit=12):
        cur = self.conn.execute(
            "SELECT id, violation_type, plate, route, timestamp, reasoning "
            "FROM violations ORDER BY rowid DESC LIMIT ?", (limit,))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def get(self, rec_id):
        cur = self.conn.execute("SELECT * FROM violations WHERE id=?", (rec_id,))
        row = cur.fetchone()
        if not row:
            return None
        return dict(zip([d[0] for d in cur.description], row))

    def update_route(self, rec_id, route):
        with self._lock:
            self.conn.execute("UPDATE violations SET route=? WHERE id=?",
                              (route, rec_id))
            self.conn.commit()

    def summary(self):
        def by(col):
            return dict(self.conn.execute(
                f"SELECT {col}, COUNT(*) FROM violations GROUP BY {col}").fetchall())
        total = self.conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
        return {"total": total, "by_violation": by("violation_type"),
                "by_route": by("route"), "by_camera": by("camera_id"),
                "by_vehicle": by("vehicle")}
