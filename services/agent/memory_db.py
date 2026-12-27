import sqlite3
from pathlib import Path
from datetime import datetime

# Database file isi folder mein banegi (baad mein .gitignore mein daal denge)
DB_PATH = Path(__file__).parent / "workout_history.db"


def init_db() -> None:
    """Create the workouts table if it doesn't exist yet."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workouts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                exercise TEXT NOT NULL,
                reps INTEGER NOT NULL,
                sets INTEGER DEFAULT 1,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def log_workout(
    exercise: str,
    reps: int,
    sets: int = 1,
    notes: str = "",
    user_id: str = "default_user",
) -> str:
    """Save a completed workout session to SQLite."""
    init_db()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO workouts (user_id, exercise, reps, sets, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, exercise.lower().strip(), reps, sets, notes, timestamp),
        )
        conn.commit()
    return f"Logged {sets}x{reps} {exercise} on {timestamp}."


def get_workout_history(
    exercise: str | None = None,
    limit: int = 5,
    user_id: str = "default_user",
) -> str:
    """Fetch recent workouts as readable text for the LLM."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        if exercise:
            rows = conn.execute(
                """
                SELECT exercise, sets, reps, notes, created_at
                FROM workouts
                WHERE user_id = ? AND exercise = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, exercise.lower().strip(), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT exercise, sets, reps, notes, created_at
                FROM workouts
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()

    if not rows:
        return "No workout history found yet."

    lines = []
    for r in rows:
        try:
            dt = datetime.strptime(r["created_at"], "%Y-%m-%d %H:%M")
            day_name = dt.strftime("%A")  # e.g., Monday, Sunday
            when = f"{day_name}, {r['created_at']}"
        except ValueError:
            when = r["created_at"]

        note_part = f" | Notes: {r['notes']}" if r["notes"] else ""
        lines.append(
            f"- {when}: {r['exercise']} ({r['sets']}x{r['reps']}){note_part}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(log_workout("squats", reps=15, sets=3, notes="Felt strong"))
    print(log_workout("pushups", reps=12, sets=2))
    print("\nRecent history:")
    print(get_workout_history(limit=5))