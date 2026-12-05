"""Leak-free compositional Indonesian prompt & dynamic gain-offset augmentation for training.

Designed strictly for the `train` split during production retraining (> 5 epochs):
- Uses ONLY `train` vocabularies (`STEM_LABELS['train']`, `LEVEL_PHRASES['train']`,
  `SENTENCE_FRAMES['train']`) and never touches validation/test/human phrasing.
- Samples arbitrary 4-stem compositional balance targets from `LEVEL_VALUES_DB` (2,401 raw states)
  so IndoBERT learns stem-to-magnitude compositionality instead of memorizing 16 static profiles.
- Enforces an explicit `HoldoutGuard` that rejects any augmented balance vector matching unseen
  holdout profiles in `test_human` or `test_synthetic` and rejects any prompt string overlapping
  `validation`, `test_synthetic`, or `test_human`.
- Provides `sample_valid_g0_db` to resample initial gain perturbations dynamically per epoch,
  eliminating static `(audio_path, g0_db)` duplication between v1 and v2 manifests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from wadidaw.data.features import (
    ACTIVE_THRESHOLD_DB,
    GAIN_MAX_DB,
    GAIN_MIN_DB,
    compute_gain_targets,
)
from wadidaw.data.prompts import (
    LEVEL_PHRASES,
    LEVEL_VALUES_DB,
    SENTENCE_FRAMES,
    STEM_LABELS,
    STEM_NAMES,
    normalize_balance_target,
)


_DISCRETE_LEVELS: tuple[int, ...] = tuple(int(v) for v in LEVEL_VALUES_DB)
_CLAUSE_JOINERS: tuple[str, ...] = (", ", ", sedangkan ", ", lalu ", ", sementara ")


def _normalize_prompt_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _round_r_key(vec: Sequence[float] | np.ndarray) -> tuple[float, float, float, float]:
    return tuple(round(float(x), 3) for x in vec)  # type: ignore[return-value]


def _load_manifest_rows(path: Path | str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["samples"]) if isinstance(data, dict) and "samples" in data else list(data)


@dataclass(frozen=True)
class HoldoutGuard:
    """Immutable set of forbidden holdout prompt strings and unseen holdout target vectors."""

    forbidden_prompts: frozenset[str]
    forbidden_balance_targets: frozenset[tuple[float, float, float, float]]

    @classmethod
    def from_manifests(
        cls,
        train_manifest: Path | str,
        val_manifest: Path | str,
        test_synthetic_manifest: Path | str,
        test_human_manifest: Path | str,
    ) -> "HoldoutGuard":
        """Build a guard excluding all val/test prompts and all unseen test balance targets."""
        train_rows = _load_manifest_rows(train_manifest)
        train_r = {_round_r_key(r["balance_target"]) for r in train_rows}

        forbidden_prompts: set[str] = set()
        forbidden_r: set[tuple[float, float, float, float]] = set()

        for path in (val_manifest, test_synthetic_manifest, test_human_manifest):
            p = Path(path)
            if not p.is_file():
                continue
            rows = _load_manifest_rows(p)
            for row in rows:
                forbidden_prompts.add(_normalize_prompt_key(str(row["prompt"])))
                rk = _round_r_key(row["balance_target"])
                if rk not in train_r:
                    forbidden_r.add(rk)

        return cls(
            forbidden_prompts=frozenset(forbidden_prompts),
            forbidden_balance_targets=frozenset(forbidden_r),
        )


def _render_compositional_prompt(
    raw_levels: tuple[int, int, int, int],
    rng: np.random.Generator,
) -> str:
    stem_vocab = STEM_LABELS["train"]
    phrase_vocab = LEVEL_PHRASES["train"]
    frames = SENTENCE_FRAMES["train"]

    order = [int(i) for i in rng.permutation(4)]

    # Group stems with identical level occasionally (e.g., "drum dan bass seimbang")
    # while keeping strictly within `train` stem and level vocabularies.
    clauses: list[str] = []
    neutral_omitted = 0
    max_neutral_omit = int(rng.integers(0, 3))  # 0, 1, or 2 neutral stems omitted
    non_zero_count = sum(1 for v in raw_levels if v != 0)

    i = 0
    while i < len(order):
        idx = order[i]
        level = raw_levels[idx]

        # Optionally omit neutral (0 dB) stem if at least 2 active descriptions remain
        if level == 0 and non_zero_count >= 2 and neutral_omitted < max_neutral_omit:
            neutral_omitted += 1
            i += 1
            continue

        # Check if next stem in permutation shares the exact same discrete level
        if (
            i + 1 < len(order)
            and raw_levels[order[i + 1]] == level
            and float(rng.random()) < 0.45
        ):
            idx2 = order[i + 1]
            s1 = stem_vocab[STEM_NAMES[idx]][int(rng.integers(len(stem_vocab[STEM_NAMES[idx]])))]
            s2 = stem_vocab[STEM_NAMES[idx2]][int(rng.integers(len(stem_vocab[STEM_NAMES[idx2]])))]
            p_variants = phrase_vocab[level]
            p_choice = p_variants[int(rng.integers(len(p_variants)))]
            conj = " dan " if float(rng.random()) < 0.75 else " serta "
            clauses.append(f"{s1}{conj}{s2} {p_choice}")
            i += 2
            continue

        s_variants = stem_vocab[STEM_NAMES[idx]]
        p_variants = phrase_vocab[level]
        s_choice = s_variants[int(rng.integers(len(s_variants)))]
        p_choice = p_variants[int(rng.integers(len(p_variants)))]
        clauses.append(f"{s_choice} {p_choice}")
        i += 1

    if not clauses:
        # All-neutral fallback
        clauses = [
            f"{stem_vocab[STEM_NAMES[k]][0]} {phrase_vocab[0][0]}"
            for k in order
        ]

    if len(clauses) == 1:
        joined = clauses[0]
    elif len(clauses) == 2:
        joiner = _CLAUSE_JOINERS[int(rng.integers(len(_CLAUSE_JOINERS)))]
        joined = f"{clauses[0]}{joiner}{clauses[1]}"
    else:
        tail_joiner = _CLAUSE_JOINERS[int(rng.integers(len(_CLAUSE_JOINERS)))]
        joined = ", ".join(clauses[:-1]) + tail_joiner + clauses[-1]

    frame = frames[int(rng.integers(len(frames)))]
    return frame.format(clauses=joined)


def generate_compositional_train_prompt(
    rng: np.random.Generator,
    guard: HoldoutGuard | None = None,
    *,
    max_attempts: int = 32,
) -> dict[str, object]:
    """Generate a leak-free compositional Indonesian training prompt and mean-centered `r`."""
    for _ in range(max_attempts):
        if float(rng.random()) < 0.04:
            raw_levels = (0, 0, 0, 0)
        else:
            picked = rng.choice(_DISCRETE_LEVELS, size=4, replace=True)
            raw_levels = (int(picked[0]), int(picked[1]), int(picked[2]), int(picked[3]))

        r_vec = normalize_balance_target(raw_levels)
        r_key = _round_r_key(r_vec)
        if guard is not None and r_key in guard.forbidden_balance_targets:
            continue

        prompt_text = _render_compositional_prompt(raw_levels, rng)
        if guard is not None and _normalize_prompt_key(prompt_text) in guard.forbidden_prompts:
            continue

        return {
            "prompt": prompt_text,
            "raw_levels_db": list(raw_levels),
            "balance_target": r_vec,
            "prompt_template": "train_compositional_aug",
        }

    raise RuntimeError("Failed to sample a non-overlapping compositional prompt within max_attempts.")


def sample_valid_g0_db(
    loudness_raw_db: Sequence[float] | np.ndarray,
    balance_target_db: Sequence[float] | np.ndarray,
    active_mask: Sequence[bool] | np.ndarray,
    rng: np.random.Generator,
    *,
    std_db: float = 1.75,
    max_abs_g0: float = 4.5,
    max_attempts: int = 16,
) -> dict[str, object]:
    """Sample a fresh per-stem initial perturbation `g0_db` keeping `g*` inside `[-18, 12] dB`."""
    l_raw = np.asarray(loudness_raw_db, dtype=np.float32)
    r_vec = np.asarray(balance_target_db, dtype=np.float32)
    mask = np.asarray(active_mask, dtype=bool)

    last_targets: dict[str, object] | None = None
    for _ in range(max_attempts):
        g0 = np.clip(rng.normal(0.0, std_db, size=4), -max_abs_g0, max_abs_g0).astype(np.float32)
        g0 = np.where(mask, g0, 0.0).astype(np.float32)
        targets = compute_gain_targets(
            loudness_raw_db=l_raw,
            balance_target_db=r_vec,
            g0_db=g0,
            active_threshold_db=ACTIVE_THRESHOLD_DB,
            clip_bounds=(GAIN_MIN_DB, GAIN_MAX_DB),
        )
        last_targets = targets
        if bool(targets["within_bounds"]):
            return targets

    assert last_targets is not None
    return last_targets
