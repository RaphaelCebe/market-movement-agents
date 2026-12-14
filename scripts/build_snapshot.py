"""Build the fixed snapshot (data/snapshot.db) and the annotated cases (data/eval/). Deterministic."""
from mma.config import DATA_DIR
from mma.data.generate import build

if __name__ == "__main__":
    stats = build(DATA_DIR / "snapshot.db", DATA_DIR / "eval")
    print("Snapshot built:", stats)
