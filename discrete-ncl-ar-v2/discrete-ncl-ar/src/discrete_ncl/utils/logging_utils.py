from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd


def save_json(data: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def save_metrics_table(rows: List[Dict[str, Any]], csv_path: str | Path, json_path: str | Path, index_col: str = "model") -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if index_col in df.columns:
        df = df.set_index(index_col)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path)
    save_json(rows, json_path)
    return df
