import hashlib, ipaddress, json, os, sqlite3, sys, time
from pathlib import Path

DB_PATH = Path(os.environ.get("BUS_TEST_DB", r"C:\Users\Nkara\mule-protocol\data\bus_test_rag.sqlite"))
WORLD_FILE = Path(os.environ.get("BUS_WORLD_FILE", r"C:\Users\Nkara\mule-protocol\data\test_world_scene.json"))
ALLOWED_SUBNET = ipaddress.ip_network(os.environ.get("BUS_ALLOWED_SUBNET", "10.1.1.0/24"))
WORKER_ID = os.environ.get("BUS_WORKER_ID", "%DeepSeek14B")

def get_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS bus_meta (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        revision_id INTEGER NOT NULL,
        scene_sha256 TEXT NOT NULL,
        updated_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS world_nodes (
        ip TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        subnet TEXT NOT NULL,
        x REAL NOT NULL, y REAL NOT NULL,
        w REAL NOT NULL CHECK (w > 0),
        h REAL NOT NULL CHECK (h > 0),
        solid INTEGER NOT NULL DEFAULT 1,
        updated_rev INTEGER NOT NULL
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS rag_recipes_fts USING fts5(
        error_code, gate, rule_text, fix_formula, golden_packet_json
    );
    CREATE TABLE IF NOT EXISTS telemetry_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL NOT NULL,
        worker_id TEXT NOT NULL,
        op TEXT NOT NULL,
        target_ip TEXT,
        ok INTEGER NOT NULL,
        gate TEXT,
        error_code TEXT,
        revision_id INTEGER NOT NULL,
        payload_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS context_checkpoints (
        checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL NOT NULL,
        worker_id TEXT NOT NULL,
        packet_id TEXT NOT NULL,
        status TEXT NOT NULL,
        revision_id INTEGER NOT NULL,
        summary_json TEXT NOT NULL
    );
    """)
    if not conn.execute("SELECT 1 FROM bus_meta WHERE id=1").fetchone():
        conn.execute("INSERT INTO bus_meta VALUES (1, 1, 'genesis', ?)", (time.time(),))
        conn.executemany(
            "INSERT INTO world_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
            [
                ("10.1.1.10", "%Player", "10.1.1.0/24", 32.0, 64.0, 32.0, 32.0, 1),
                ("10.1.1.14", "%Wall",   "10.1.1.0/24", 200.0, 100.0, 32.0, 200.0, 1),
            ],
        )
        conn.executemany(
            "INSERT INTO rag_recipes_fts VALUES (?, ?, ?, ?, ?)",
            [
                ("SOLID_OVERLAP", "GI_3_SAFETY",
                 "Solid AABBs may touch edges (0.0 gap) but overlap > 1e-6 px is rejected.",
                 "Place target at collider.x - target.w (left snap) or collider.x + collider.w (right snap).",
                 '{"op":"upsert_node","ip":"10.1.1.15","name":"%Crate","x":168,"y":120,"w":32,"h":32,"solid":1}'),
                ("SUBNET_ISOLATION", "GI_2_ISOLATION",
                 "Worker token is scoped strictly to its assigned /24 CIDR.",
                 "Abort cross-subnet read/write; only address hosts inside allowed_subnet.",
                 '{"op":"inspect","subnet":"10.1.1.0/24"}'),
                ("RESERVED_HOST", "GI_1_BOUNDARY",
                 "Host octets .1 through .9 are reserved infrastructure gateways.",
                 "Allocate host octets .10 through .254 using next_free_ip from bus_inspect.",
                 '{"op":"upsert_node","ip":"10.1.1.16","name":"%Node","x":64,"y":64,"w":32,"h":32,"solid":1}'),
                ("STALE_REVISION", "OCC_LOCK",
                 "base_revision does not match current bus_meta.revision_id.",
                 "Call bus_inspect() to fetch current revision_id and retry bus_execute().",
                 '{"op":"inspect","subnet":"10.1.1.0/24"}'),
                ("FSGUARD_PATH", "GI_1_BOUNDARY",
                 "Relative traversal (..), symlinks, or paths outside canonical world_file are blocked.",
                 "Omit file_path; bus_execute writes exclusively via O_NOFOLLOW to registered WORLD_FILE.",
                 '{"op":"upsert_node","ip":"10.1.1.16","name":"%Node","x":64,"y":64,"w":32,"h":32,"solid":1}')
            ],
        )
    conn.close()

def lookup_rag(conn: sqlite3.Connection, code: str) -> dict:
    row = conn.execute(
        "SELECT gate, rule_text, fix_formula, golden_packet_json FROM rag_recipes_fts WHERE error_code MATCH ?",
        (code,),
    ).fetchone()
    if not row:
        return {"rule": "Unknown gate violation", "fix": "Call bus_inspect()"}
    return {
        "gate": row["gate"],
        "rule": row["rule_text"],
        "fix_formula": row["fix_formula"],
        "golden_example": json.loads(row["golden_packet_json"]),
    }

def aabb_overlap(a: dict, b: dict) -> bool:
    eps = 1e-6
    return not (
        a["x"] + a["w"] <= b["x"] + eps or
        b["x"] + b["w"] <= a["x"] + eps or
        a["y"] + a["h"] <= b["y"] + eps or
        b["y"] + b["h"] <= a["y"] + eps
    )

def bus_inspect(subnet: str = "10.1.1.0/24") -> dict:
    conn = get_db()
    meta = conn.execute("SELECT revision_id, scene_sha256 FROM bus_meta WHERE id=1").fetchone()
    net = ipaddress.ip_network(subnet)
    if net != ALLOWED_SUBNET:
        conn.execute(
            "INSERT INTO telemetry_events VALUES (NULL,?,?,?,?,0,'GI_2_ISOLATION','SUBNET_ISOLATION',?,?)",
            (time.time(), WORKER_ID, "bus_inspect", subnet, meta["revision_id"], json.dumps({"subnet": subnet})),
        )
        return {"ok": False, "code": "SUBNET_ISOLATION", "rag_remediation": lookup_rag(conn, "SUBNET_ISOLATION")}

    nodes = [dict(r) for r in conn.execute("SELECT * FROM world_nodes WHERE subnet=?", (subnet,)).fetchall()]
    used_octets = {int(n["ip"].split(".")[-1]) for n in nodes}
    next_free = next(f"10.1.1.{i}" for i in range(10, 255) if i not in used_octets)
    checkpoints = [dict(r) for r in conn.execute(
        "SELECT packet_id, status, revision_id, summary_json FROM context_checkpoints ORDER BY checkpoint_id DESC LIMIT 5"
    ).fetchall()]
    return {
        "ok": True,
        "revision_id": meta["revision_id"],
        "scene_sha256": meta["scene_sha256"],
        "allowed_subnet": str(ALLOWED_SUBNET),
        "next_free_ip": next_free,
        "nodes": nodes,
        "recent_checkpoints": checkpoints,
    }

def bus_execute(base_revision: int, action: dict) -> dict:
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    try:
        meta = conn.execute("SELECT revision_id, scene_sha256 FROM bus_meta WHERE id=1").fetchone()
        cur_rev = meta["revision_id"]

        def reject(gate: str, code: str, extra: dict = None) -> dict:
            rag = lookup_rag(conn, code)
            if extra:
                rag.update(extra)
            conn.execute(
                "INSERT INTO telemetry_events VALUES (NULL,?,?,?,?,0,?,?,?,?)",
                (time.time(), WORKER_ID, "bus_execute", action.get("ip"), gate, code, cur_rev, json.dumps(action)),
            )
            conn.execute("COMMIT")
            return {"ok": False, "revision_id": cur_rev, "failed_gate": gate, "code": code, "rag_remediation": rag}

        if base_revision != cur_rev:
            return reject("OCC_LOCK", "STALE_REVISION", {"expected_revision": cur_rev})

        raw_path = str(action.get("file_path", ""))
        if ".." in raw_path or raw_path.startswith(("/", "\\")) or ":" in raw_path:
            return reject("GI_1_BOUNDARY", "FSGUARD_PATH")

        ip_obj = ipaddress.ip_address(action["ip"])
        if ip_obj not in ALLOWED_SUBNET:
            return reject("GI_2_ISOLATION", "SUBNET_ISOLATION")
        if int(action["ip"].split(".")[-1]) < 10:
            return reject("GI_1_BOUNDARY", "RESERVED_HOST")
        if float(action["w"]) <= 0 or float(action["h"]) <= 0:
            return reject("GI_1_BOUNDARY", "INVALID_BOUNDS", {"rule": "w and h must be > 0"})

        cand = {
            "ip": action["ip"], "name": action["name"], "subnet": str(ALLOWED_SUBNET),
            "x": float(action["x"]), "y": float(action["y"]),
            "w": float(action["w"]), "h": float(action["h"]),
            "solid": int(action.get("solid", 1)),
        }
        if cand["solid"] == 1:
            others = conn.execute("SELECT * FROM world_nodes WHERE ip != ? AND solid = 1", (cand["ip"],)).fetchall()
            for o in others:
                od = dict(o)
                if aabb_overlap(cand, od):
                    snap_left = {**cand, "x": od["x"] - cand["w"]}
                    return reject("GI_3_SAFETY", "SOLID_OVERLAP", {
                        "colliding_node": od,
                        "computed_valid_patch": snap_left,
                    })

        new_rev = cur_rev + 1
        conn.execute(
            """INSERT INTO world_nodes VALUES (:ip,:name,:subnet,:x,:y,:w,:h,:solid,:rev)
               ON CONFLICT(ip) DO UPDATE SET name=:name,x=:x,y=:y,w=:w,h=:h,solid=:solid,updated_rev=:rev""",
            {**cand, "rev": new_rev},
        )
        all_nodes = [dict(r) for r in conn.execute("SELECT * FROM world_nodes ORDER BY ip").fetchall()]
        serialized = json.dumps({"revision_id": new_rev, "nodes": all_nodes}, indent=2).encode("utf-8")
        new_sha = hashlib.sha256(serialized).hexdigest()

        # Atomic O_NOFOLLOW write (no symlink escape)
        WORLD_FILE.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(WORLD_FILE), flags, 0o644)
        try:
            os.write(fd, serialized)
        finally:
            os.close(fd)

        conn.execute("UPDATE bus_meta SET revision_id=?, scene_sha256=?, updated_at=? WHERE id=1",
                     (new_rev, new_sha, time.time()))
        conn.execute(
            "INSERT INTO telemetry_events VALUES (NULL,?,?,?,?,1,'COMMIT','OK',?,?)",
            (time.time(), WORKER_ID, "bus_execute", cand["ip"], new_rev, json.dumps(cand)),
        )
        conn.execute("COMMIT")
        return {"ok": True, "revision_id": new_rev, "scene_sha256": new_sha, "committed_node": cand}
    except Exception as exc:
        conn.execute("ROLLBACK")
        return {"ok": False, "code": "INTERNAL_BUS_ERROR", "detail": str(exc)}

def bus_execute_batch(base_revision: int, actions: list[dict]) -> dict:
    """Atomically validate and commit multiple node mutations in a single transaction."""
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    try:
        meta = conn.execute("SELECT revision_id, scene_sha256 FROM bus_meta WHERE id=1").fetchone()
        cur_rev = meta["revision_id"]

        def reject(gate: str, code: str, target_ip: str = None, extra: dict = None) -> dict:
            rag = lookup_rag(conn, code)
            if extra:
                rag.update(extra)
            conn.execute("ROLLBACK")
            conn.execute(
                "INSERT INTO telemetry_events VALUES (NULL,?,?,?,?,0,?,?,?,?)",
                (time.time(), WORKER_ID, "bus_execute_batch", target_ip, gate, code, cur_rev, json.dumps(actions)),
            )
            return {"ok": False, "revision_id": cur_rev, "failed_gate": gate, "code": code, "rag_remediation": rag}

        if base_revision != cur_rev:
            return reject("OCC_LOCK", "STALE_REVISION", extra={"expected_revision": cur_rev})

        staged: list[dict] = []
        staged_by_ip: dict[str, dict] = {}
        existing_nodes = {
            r["ip"]: dict(r)
            for r in conn.execute("SELECT * FROM world_nodes WHERE solid = 1").fetchall()
        }

        for idx, action in enumerate(actions):
            raw_path = str(action.get("file_path", ""))
            if ".." in raw_path or raw_path.startswith(("/", "\\")) or ":" in raw_path:
                return reject("GI_1_BOUNDARY", "FSGUARD_PATH", action.get("ip"), {"failed_index": idx})

            ip_obj = ipaddress.ip_address(action["ip"])
            if ip_obj not in ALLOWED_SUBNET:
                return reject("GI_2_ISOLATION", "SUBNET_ISOLATION", action.get("ip"), {"failed_index": idx})
            if int(action["ip"].split(".")[-1]) < 10:
                return reject("GI_1_BOUNDARY", "RESERVED_HOST", action.get("ip"), {"failed_index": idx})
            if float(action["w"]) <= 0 or float(action["h"]) <= 0:
                return reject("GI_1_BOUNDARY", "INVALID_BOUNDS", action.get("ip"), {"rule": "w and h must be > 0", "failed_index": idx})

            cand = {
                "ip": action["ip"], "name": action["name"], "subnet": str(ALLOWED_SUBNET),
                "x": float(action["x"]), "y": float(action["y"]),
                "w": float(action["w"]), "h": float(action["h"]),
                "solid": int(action.get("solid", 1)),
            }
            if cand["solid"] == 1:
                colliders = [
                    *(n for ip, n in existing_nodes.items() if ip != cand["ip"] and ip not in staged_by_ip),
                    *(n for ip, n in staged_by_ip.items() if ip != cand["ip"] and n["solid"] == 1),
                ]
                for od in colliders:
                    if aabb_overlap(cand, od):
                        snap_left = {**cand, "x": od["x"] - cand["w"]}
                        return reject("GI_3_SAFETY", "SOLID_OVERLAP", cand["ip"], {
                            "failed_index": idx,
                            "colliding_node": od,
                            "computed_valid_patch": snap_left,
                        })
            staged.append(cand)
            staged_by_ip[cand["ip"]] = cand

        new_rev = cur_rev + 1
        for cand in staged:
            conn.execute(
                """INSERT INTO world_nodes VALUES (:ip,:name,:subnet,:x,:y,:w,:h,:solid,:rev)
                   ON CONFLICT(ip) DO UPDATE SET name=:name,x=:x,y=:y,w=:w,h=:h,solid=:solid,updated_rev=:rev""",
                {**cand, "rev": new_rev},
            )
        all_nodes = [dict(r) for r in conn.execute("SELECT * FROM world_nodes ORDER BY ip").fetchall()]
        serialized = json.dumps({"revision_id": new_rev, "nodes": all_nodes}, indent=2).encode("utf-8")
        new_sha = hashlib.sha256(serialized).hexdigest()

        WORLD_FILE.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(WORLD_FILE), flags, 0o644)
        try:
            os.write(fd, serialized)
        finally:
            os.close(fd)

        conn.execute("UPDATE bus_meta SET revision_id=?, scene_sha256=?, updated_at=? WHERE id=1",
                     (new_rev, new_sha, time.time()))
        conn.execute(
            "INSERT INTO telemetry_events VALUES (NULL,?,?,?,?,1,'COMMIT','OK',?,?)",
            (time.time(), WORKER_ID, "bus_execute_batch", ",".join(c["ip"] for c in staged), new_rev, json.dumps(staged)),
        )
        conn.execute("COMMIT")
        return {"ok": True, "revision_id": new_rev, "scene_sha256": new_sha, "committed_nodes": staged}
    except Exception as exc:
        conn.execute("ROLLBACK")
        return {"ok": False, "code": "INTERNAL_BUS_ERROR", "detail": str(exc)}

def bus_checkpoint(packet_id: str, status: str, summary: dict) -> dict:
    conn = get_db()
    rev = conn.execute("SELECT revision_id FROM bus_meta WHERE id=1").fetchone()["revision_id"]
    conn.execute(
        "INSERT INTO context_checkpoints VALUES (NULL,?,?,?,?,?,?)",
        (time.time(), WORKER_ID, packet_id, status, rev, json.dumps(summary)),
    )
    return {"ok": True, "saved_checkpoint": packet_id, "revision_id": rev}
