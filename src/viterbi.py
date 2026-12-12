"""Task 3: From-scratch log-space Viterbi decoder (NumPy arrays only)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ViterbiTrace:
    """Detailed step-by-step trace of Viterbi decoding for a short sentence."""

    words: list[str]
    mapped_words: list[str]
    tags: list[str]
    V: np.ndarray            # shape (n, |T|)
    bp: np.ndarray           # shape (n, |T|), int indices; bp[0] unused (-1)
    step_candidates: list[np.ndarray]  # for i=1..n-1: shape (|T|, |T|) = V[i-1, t'] + log_A[t', t]
    best_last_idx: int
    best_log_prob: float
    predicted_indices: list[int]
    predicted_tags: list[str]


def initialise(log_pi: np.ndarray, log_B_w1: np.ndarray) -> np.ndarray:
    """Step 1 — Initialisation: V_1(t) = log pi(t) + log B(t, w_1)."""
    return log_pi + log_B_w1


def recursion_step(
    V_prev: np.ndarray,
    log_A: np.ndarray,
    log_B_wi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step 2 — Recursion at position i:
    V_i(t) = max_{t'} [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i)
    bp_i(t) = argmax_{t'} [V_{i-1}(t') + log A(t' -> t)]
    """
    # candidates[t', t] = V_{i-1}(t') + log A(t' -> t)
    candidates = V_prev[:, None] + log_A
    bp_i = np.argmax(candidates, axis=0)
    best_prev = candidates[bp_i, np.arange(log_A.shape[1])]
    V_i = best_prev + log_B_wi
    return V_i, bp_i, candidates


def terminate(V_last: np.ndarray) -> tuple[int, float]:
    """Step 3 — Termination: t_n* = argmax_t V_n(t)."""
    best_idx = int(np.argmax(V_last))
    return best_idx, float(V_last[best_idx])


def backtrack(bp: np.ndarray, best_last_idx: int) -> list[int]:
    """Step 4 — Backtracking: for i = n ... 2, t_{i-1}* = bp_i(t_i*)."""
    n = bp.shape[0]
    path = [0] * n
    path[n - 1] = best_last_idx
    for i in range(n - 1, 0, -1):
        path[i - 1] = int(bp[i, path[i]])
    return path


def viterbi_decode(
    words: list[str],
    tags: list[str],
    word_to_idx: dict[str, int],
    unk_idx: int,
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
) -> tuple[list[str], float, list[bool]]:
    """Decode a single sentence in log space using Viterbi.

    Returns (predicted_tags, best_log_prob, is_unk_mask).
    """
    if not words:
        return [], 0.0, []

    n = len(words)
    num_tags = len(tags)
    is_unk = [w not in word_to_idx for w in words]
    word_indices = [word_to_idx.get(w, unk_idx) for w in words]

    V = np.empty((n, num_tags), dtype=np.float64)
    bp = np.full((n, num_tags), -1, dtype=np.int64)

    # 1. Initialisation
    V[0] = initialise(log_pi, log_B[:, word_indices[0]])

    # 2. Recursion & backpointers
    for i in range(1, n):
        V[i], bp[i], _ = recursion_step(V[i - 1], log_A, log_B[:, word_indices[i]])

    # 3. Termination
    best_last_idx, best_log_prob = terminate(V[n - 1])

    # 4. Backtracking
    best_path_indices = backtrack(bp, best_last_idx)
    pred_tags = [tags[idx] for idx in best_path_indices]
    return pred_tags, best_log_prob, is_unk


def viterbi_decode_with_trace(
    words: list[str],
    tags: list[str],
    word_to_idx: dict[str, int],
    unk_idx: int,
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
) -> ViterbiTrace:
    """Decode a sentence while preserving all intermediate matrices for a worked trace."""
    n = len(words)
    num_tags = len(tags)
    mapped_words = [w if w in word_to_idx else "<UNK>" for w in words]
    word_indices = [word_to_idx.get(w, unk_idx) for w in words]

    V = np.empty((n, num_tags), dtype=np.float64)
    bp = np.full((n, num_tags), -1, dtype=np.int64)
    step_candidates: list[np.ndarray] = []

    # 1. Initialisation
    V[0] = initialise(log_pi, log_B[:, word_indices[0]])

    # 2. Recursion
    for i in range(1, n):
        V[i], bp[i], cand = recursion_step(V[i - 1], log_A, log_B[:, word_indices[i]])
        step_candidates.append(cand)

    # 3. Termination
    best_last_idx, best_log_prob = terminate(V[n - 1])

    # 4. Backtracking
    pred_indices = backtrack(bp, best_last_idx)
    pred_tags = [tags[idx] for idx in pred_indices]

    return ViterbiTrace(
        words=words,
        mapped_words=mapped_words,
        tags=tags,
        V=V,
        bp=bp,
        step_candidates=step_candidates,
        best_last_idx=best_last_idx,
        best_log_prob=best_log_prob,
        predicted_indices=pred_indices,
        predicted_tags=pred_tags,
    )


def compute_raw_probability_product(
    words: list[str],
    pred_tags: list[str],
    tag_to_idx: dict[str, int],
    word_to_idx: dict[str, int],
    unk_idx: int,
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
) -> tuple[float, float]:
    """Compute both the raw float64 probability product and the log-space sum for a path.

    Demonstrates float64 underflow on long sentences.
    """
    w0 = word_to_idx.get(words[0], unk_idx)
    t0 = tag_to_idx[pred_tags[0]]
    raw_prod = float(pi[t0]) * float(B[t0, w0])
    log_sum = float(np.log(pi[t0]) + np.log(B[t0, w0]))

    prev_t = t0
    for w, t_str in zip(words[1:], pred_tags[1:]):
        wi = word_to_idx.get(w, unk_idx)
        ti = tag_to_idx[t_str]
        raw_prod *= float(A[prev_t, ti]) * float(B[ti, wi])
        log_sum += float(np.log(A[prev_t, ti]) + np.log(B[ti, wi]))
        prev_t = ti

    return raw_prod, log_sum
