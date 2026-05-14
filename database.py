# database.py
import mysql.connector
from mysql.connector import Error
import datetime

DB_CONFIG = {
    'host':     '127.0.0.1',
    'user':     'root',
    'password': '',          # Set your WAMP root password here if any
    'database': 'fishfinal'
}

# ── Internal: simple result object ──────────────────────────────
class FishRecord:
    def __init__(self, row):
        self.id          = row[0]
        self.image_path  = row[1]
        self.status      = row[2]
        self.disease     = row[3]
        self.explanation = row[4]
        self.feeding     = row[5]
        self.treatment   = row[6]
        self.medical     = row[7]
        self.lifespan    = row[8]
        self.timestamp   = row[9]  # datetime object from MySQL

def _connect():
    return mysql.connector.connect(**DB_CONFIG)

# ── INSERT ───────────────────────────────────────────────────────
def insert_result(image_path, status, disease, explanation,
                  feeding, treatment, medical, lifespan):
    conn = cursor = None
    try:
        conn   = _connect()
        cursor = conn.cursor()
        sql = """
            INSERT INTO fish
              (image_path, status, disease, explanation,
               feeding, treatment, medical, lifespan, timestamp)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """
        cursor.execute(sql, (
            image_path,
            status,
            disease  if disease  else 'None',
            explanation,
            feeding,
            treatment,
            medical,
            lifespan,
            datetime.datetime.now()
        ))
        conn.commit()
        print(f"[DB] Inserted record id={cursor.lastrowid}")
    except Error as e:
        print(f"[DB] Insert error: {e}")
    finally:
        if cursor: cursor.close()
        if conn and conn.is_connected(): conn.close()

# ── SELECT ALL ───────────────────────────────────────────────────
def get_all_results():
    conn = cursor = None
    try:
        conn   = _connect()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, image_path, status, disease, explanation,
                   feeding, treatment, medical, lifespan, timestamp
            FROM fish ORDER BY id DESC
        """)
        rows = cursor.fetchall()
        return [FishRecord(r) for r in rows]
    except Error as e:
        print(f"[DB] Fetch error: {e}")
        return []
    finally:
        if cursor: cursor.close()
        if conn and conn.is_connected(): conn.close()

# ── SELECT ONE ───────────────────────────────────────────────────
def get_result_by_id(record_id):
    conn = cursor = None
    try:
        conn   = _connect()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, image_path, status, disease, explanation,
                   feeding, treatment, medical, lifespan, timestamp
            FROM fish WHERE id = %s
        """, (record_id,))
        row = cursor.fetchone()
        return FishRecord(row) if row else None
    except Error as e:
        print(f"[DB] Fetch one error: {e}")
        return None
    finally:
        if cursor: cursor.close()
        if conn and conn.is_connected(): conn.close()

# ── CLEAR ALL ────────────────────────────────────────────────────
def clear_all_results():
    conn = cursor = None
    try:
        conn   = _connect()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM fish")
        conn.commit()
        print("[DB] All records cleared.")
    except Error as e:
        print(f"[DB] Clear error: {e}")
    finally:
        if cursor: cursor.close()
        if conn and conn.is_connected(): conn.close()

# ── DASHBOARD STATS ──────────────────────────────────────────────
def get_dashboard_stats():
    conn = cursor = None
    try:
        conn   = _connect()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM fish")
        total = cursor.fetchone()[0] or 0

        cursor.execute("SELECT COUNT(*) FROM fish WHERE status='Healthy'")
        healthy = cursor.fetchone()[0] or 0

        cursor.execute("SELECT COUNT(*) FROM fish WHERE status='Unhealthy'")
        unhealthy = cursor.fetchone()[0] or 0

        cursor.execute("""
            SELECT disease, COUNT(*) as cnt
            FROM fish
            WHERE disease IS NOT NULL AND disease != 'None'
            GROUP BY disease
            ORDER BY cnt DESC
        """)
        disease_stats = cursor.fetchall()
        disease_count = len(disease_stats)

        # Recent 10 records
        cursor.execute("""
            SELECT id, image_path, status, disease, explanation,
                   feeding, treatment, medical, lifespan, timestamp
            FROM fish ORDER BY id DESC LIMIT 10
        """)
        recent = [FishRecord(r) for r in cursor.fetchall()]

        return {
            'total':         total,
            'healthy':       healthy,
            'unhealthy':     unhealthy,
            'disease_count': disease_count,
            'disease_stats': disease_stats,
            'recent':        recent
        }
    except Error as e:
        print(f"[DB] Stats error: {e}")
        return {
            'total': 0, 'healthy': 0, 'unhealthy': 0,
            'disease_count': 0, 'disease_stats': [], 'recent': []
        }
    finally:
        if cursor: cursor.close()
        if conn and conn.is_connected(): conn.close()