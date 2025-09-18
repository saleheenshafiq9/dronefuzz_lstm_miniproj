import numpy as np

def make_windows(M: np.ndarray, window: int) -> np.ndarray:
    """Build overlapping windows from a (T,F) matrix.
    Returns array of shape (N, window, F) where N = T - window.
    """
    seqs = [M[i:i+window] for i in range(0, len(M)-window)]
    return np.asarray(seqs, dtype=np.float32)
