import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from pymavlink import dfreader

RCOU_FIELDS = ["C1","C2","C3","C4","C5","C6","C7","C8"]

def read_df_bin_rcou(bin_path: str) -> pd.DataFrame:
    """
    Parse ArduPilot DataFlash .BIN and extract RCOU (servo outputs) into a DataFrame.
    Columns: TimeUS (if available) + C1..C8
    """
    # dfreader picks the right reader based on file content
    rdr = dfreader.DFReader_binary(bin_path)
    rows = []
    t0 = None
    for m in rdr:
        # Expect m.get_type() like 'RCOU'; fields via m.to_dict()
        if m.get_type() == "RCOU":
            d = m.to_dict()
            # normalize time
            t = d.get("TimeUS", None)
            if t is not None:
                if t0 is None: t0 = t
                d["t"] = (t - t0) * 1e-6  # seconds
            else:
                d["t"] = np.nan
            row = {"t": d["t"]}
            for f in RCOU_FIELDS:
                if f in d:
                    row[f] = d[f]
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No RCOU rows found in {bin_path}")
    df = pd.DataFrame(rows).fillna(method="ffill").fillna(0)
    # Keep only present columns
    cols = ["t"] + [c for c in RCOU_FIELDS if c in df.columns]
    return df[cols]

def make_feature_matrix(df: pd.DataFrame, feature_fields: List[str], add_deltas: bool=True) -> np.ndarray:
    """
    Build (T,F) feature matrix from dataframe columns. Adds deltas if requested.
    """
    M = df[feature_fields].astype(np.float32).values  # (T, F)
    if add_deltas:
        dM = np.vstack([np.zeros((1, M.shape[1]), dtype=M.dtype), np.diff(M, axis=0)])
        M = np.concatenate([M, dM], axis=1)  # (T, 2F)
    return M

def load_folder_to_dataset(data_dir: str, feature_fields: List[str], add_deltas: bool=True) -> Tuple[np.ndarray, List[str], Dict[str,np.ndarray]]:
    """
    Load all .BIN files in data_dir, return concatenated feature matrix and per-log splits.
    Returns:
      big_M: concatenated (sum_T, F)
      names: list of log basenames
      perlog: dict name->(T,F) arrays
    """
    names, perlog = [], {}
    for fn in sorted(os.listdir(data_dir)):
        if fn.lower().endswith(".bin"):
            path = os.path.join(data_dir, fn)
            try:
                df = read_df_bin_rcou(path)
                M = make_feature_matrix(df, feature_fields, add_deltas=add_deltas)
                perlog[os.path.splitext(fn)[0]] = M
                names.append(os.path.splitext(fn)[0])
            except Exception as e:
                print(f"[WARN] skipping {fn}: {e}")
    if not names:
        raise RuntimeError("No BIN files parsed in data_dir")
    big_M = np.concatenate([perlog[n] for n in names], axis=0)
    return big_M, names, perlog
