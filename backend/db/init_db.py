"""Initialize the SQLite database with synthetic water network data."""

from pathlib import Path

from backend.utils.generate import generate_synthetic_bursts, generate_synthetic_pipes

WATER_MAIN_MATERIALS = {
    "Ductile Iron": 0.35,
    "PVC": 0.30,
    "Cast Iron": 0.20,
    "HDPE": 0.10,
    "Other": 0.05,
}

TOTAL_LENGTH_KM = 55_000
YEARS = list(range(2015, 2026))
MIN_BURSTS_PER_YEAR = 6_500
MAX_BURSTS_PER_YEAR = 8_500

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "datasets" / "water_network.db"


def init_db(*, force: bool = False) -> None:
    """Generate synthetic pipe and burst data and write them to the SQLite database.

    Args:
        force: When ``True``, overwrite any existing tables.  Defaults to
               ``False`` to prevent accidental data loss.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic pipes...")
    pipes_df = generate_synthetic_pipes(WATER_MAIN_MATERIALS, TOTAL_LENGTH_KM)
    print(f"  Generated {len(pipes_df):,} pipes.")

    print("Generating synthetic bursts...")
    bursts_df = generate_synthetic_bursts(pipes_df, YEARS, MIN_BURSTS_PER_YEAR, MAX_BURSTS_PER_YEAR)
    print(f"  Generated {len(bursts_df):,} burst events.")

    if_exists = "replace" if force else "fail"
    conn = None
    try:
        conn = __import__("sqlite3").connect(str(DB_PATH))
        pipes_df.to_sql("pipes", conn, if_exists=if_exists, index=False)
        bursts_df.to_sql("bursts", conn, if_exists=if_exists, index=False)
    except ValueError as exc:
        raise SystemExit(
            f"\nDatabase already exists at {DB_PATH}.\n"
            "Run with --force to overwrite: python -m backend.db.init_db --force"
        ) from exc
    finally:
        if conn:
            conn.close()

    print(f"Database written to {DB_PATH}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic water network data and write to SQLite."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the database if it already exists.",
    )
    args = parser.parse_args()
    init_db(force=args.force)
