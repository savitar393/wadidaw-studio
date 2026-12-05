"""Leak-free Indonesian 3-Band EQ prompt corpus, compositional augmentation, and rule baseline.

Follows the split-isolation methodology of `wadidaw/data/prompts.py` and
`wadidaw/data/prompt_augmentation.py`:
- Canonical 4-stem x 3-band ordering: `(vocals, drums, bass, other)` x `(low, mid, high)`.
- Zero-mean centering across the 3 bands per stem (`sum_b tau[i, b] == 0`) so Stage 2 EQ
  controls tonal balance without disturbing Stage 1 broadband gain staging.
- Strictly disjoint tonal and band-adjustment vocabularies across `train`, `validation`,
  and `test` splits to evaluate genuine Indonesian phrasing generalization.
- Includes ~20-25% neutral gain-only prompts (`tau = 0`) so the EQ text branch learns not
  to hallucinate tonal changes when the user only requests volume balance changes.
- Includes a 160-prompt natural Indonesian `test_human_eq` benchmark and `EQHoldoutGuard`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from wadidaw.data.prompts import (
    LEVEL_PHRASES,
    STEM_LABELS,
    STEM_NAMES,
)
from wadidaw.dsp_eq import EQ_MAX_DB, EQ_MIN_DB, N_EQ_BANDS, center_eq_bands_np


# Zero-mean semantic tonal archetypes (low, mid, high) in dB.
EQ_TONE_PROFILES: dict[str, tuple[float, float, float]] = {
    "warm": (2.5, 0.5, -3.0),
    "bright_crisp": (-2.0, -0.5, 2.5),
    "clean_unmuddy": (-2.5, 1.0, 1.5),
    "thick_round": (3.0, -1.0, -2.0),
    "vocal_presence": (-1.5, 2.5, -1.0),
    "smooth_soft": (1.5, 0.5, -2.0),
    "neutral": (0.0, 0.0, 0.0),
}

EQ_TONE_NAMES: tuple[str, ...] = tuple(EQ_TONE_PROFILES.keys())
NON_NEUTRAL_TONES: tuple[str, ...] = tuple(k for k in EQ_TONE_NAMES if k != "neutral")

# Strictly split-disjoint semantic tonal descriptor phrases in natural Indonesian studio language.
EQ_TONE_PHRASES: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "warm": (
            "terasa hangat",
            "lebih hangat",
            "berkarakter hangat",
            "dibuat hangat",
            "bernuansa hangat",
            "kesan hangat",
            "lebih warm",
            "warna suara hangat",
        ),
        "bright_crisp": (
            "lebih cerah",
            "lebih jernih",
            "terasa crisp",
            "lebih berkilau",
            "lebih renyah",
            "lebih terang di atas",
            "jernih dan terbuka",
            "kesan lebih bening",
        ),
        "clean_unmuddy": (
            "tidak mendem",
            "lebih bersih",
            "kurangi kesan mendem",
            "bersihkan area keruh",
            "bebas mendem",
            "lebih rapi dan bersih",
            "hilangkan kesan berat",
            "kurangi suara keruh",
        ),
        "thick_round": (
            "lebih tebal",
            "terasa bulat",
            "lebih padat berisi",
            "lebih penuh dan bulat",
            "lebih nendang di bawah",
            "berbobot tebal",
            "lebih kokoh berisi",
            "terasa penuh mantap",
        ),
        "vocal_presence": (
            "lebih hadir di tengah",
            "lebih fokus di mid",
            "artikulasi lebih jelas",
            "midrange lebih tegas",
            "fokus mid lebih kentara",
            "kejelasan tengah ditingkatkan",
            "detail tengah lebih jelas",
            "karakter mid lebih menonjol",
        ),
        "smooth_soft": (
            "lebih lembut di atas",
            "tidak tajam",
            "lebih halus di treble",
            "tidak menusuk telinga",
            "ujung atas lebih kalem",
            "redam ketajaman atas",
            "lebih halus tanpa desis",
            "nada tinggi lebih lembut",
        ),
        "neutral": (
            "tone netral",
            "warna suara natural",
            "EQ tetap rata",
            "dibiarkan alami",
            "tanpa ubah warna suara",
            "karakter EQ standar",
        ),
    },
    "validation": {
        "warm": (
            "terdengar lebih hangat",
            "punya kehangatan alami",
            "diberi sentuhan hangat",
            "terasa warm dan ramah",
        ),
        "bright_crisp": (
            "terdengar lebih cerah",
            "dibuat lebih jernih dan crisp",
            "lebih terang berkilau",
            "kesan lebih renyah di atas",
        ),
        "clean_unmuddy": (
            "dirapikan biar tidak mendem",
            "dibersihkan dari kesan keruh",
            "lebih bersih tanpa gumpalan",
            "hilangkan rasa mendem",
        ),
        "thick_round": (
            "dibuat lebih bulat dan tebal",
            "bobot suara lebih padat",
            "terdengar lebih berisi dan penuh",
            "lebih tebal mantap di bawah",
        ),
        "vocal_presence": (
            "area tengah dibuat lebih tegas",
            "artikulasi suara lebih hadir",
            "rentang mid diperjelas",
            "fokus midrange lebih maju",
        ),
        "smooth_soft": (
            "sisi atas dibuat lebih lembut",
            "dihaluskan agar tidak menusuk",
            "treble dibuat lebih kalem",
            "lebih teduh dan tidak tajam",
        ),
        "neutral": (
            "warna nada tetap netral",
            "EQ dibiarkan apa adanya",
            "tanpa perubahan tonal",
            "spektrum dijaga natural",
        ),
    },
    "test": {
        "warm": (
            "karakter dibuat hangat alami",
            "suara terasa lebih hangat",
            "kesan analog yang hangat",
            "nada dibuat lebih warm",
        ),
        "bright_crisp": (
            "dibuat lebih berkilau jernih",
            "nuansa atas lebih terbuka cerah",
            "terdengar lebih bening crisp",
            "sisi tinggi lebih terang renyah",
        ),
        "clean_unmuddy": (
            "bersihkan bagian bawah yang mendem",
            "lebih lega dan tidak keruh",
            "rapikan supaya jauh dari mendem",
            "dibuat bersih tanpa suara berat",
        ),
        "thick_round": (
            "dibuat lebih penuh dan padat",
            "karakter lebih gemuk bulat",
            "bobot bawah terasa lebih tebal",
            "suara lebih kokoh dan berisi",
        ),
        "vocal_presence": (
            "pertegas detail di rentang tengah",
            "kejernihan midrange lebih menonjol",
            "bagian mid dibuat lebih hadir",
            "artikulasi tengah lebih mantap",
        ),
        "smooth_soft": (
            "redam sisi tinggi agar lebih halus",
            "ujung treble dibuat lebih lembut",
            "nada atas lebih jinak tidak tajam",
            "karakter atas lebih halus empuk",
        ),
        "neutral": (
            "biarkan warna frekuensi tetap rata",
            "tidak perlu ubah EQ",
            "tonalitas tetap seimbang asli",
            "spektrum dibiarkan netral",
        ),
    },
}

# Strictly split-disjoint natural band names for explicit band-level adjustments.
EQ_BAND_LABELS: dict[str, dict[int, tuple[str, ...]]] = {
    "train": {
        0: ("low", "frekuensi rendah", "area bawah", "area low", "bagian bawah", "sisi bawah", "low-end"),
        1: ("mid", "midrange", "area tengah", "frekuensi tengah", "bagian tengah", "area mid", "sektor tengah"),
        2: ("high", "treble", "frekuensi tinggi", "nada tinggi", "sisi atas", "ujung atas", "area high"),
    },
    "validation": {
        0: ("nada rendah", "rentang low", "bagian low", "frekuensi bawah"),
        1: ("rentang mid", "sektor midrange", "bagian mid", "frekuensi mid"),
        2: ("rentang high", "ujung treble", "bagian treble", "frekuensi atas"),
    },
    "test": {
        0: ("jalur low-end", "spektrum rendah", "rentang bawah", "sisi low"),
        1: ("spektrum tengah", "rentang midrange", "jalur mid", "sisi tengah"),
        2: ("spektrum atas", "rentang treble", "sisi tinggi", "jalur high"),
    },
}

# Split-disjoint natural directional verbs and intensities mapped to raw band delta (dB).
EQ_BAND_ADJ_PHRASES: dict[str, dict[int, tuple[str, ...]]] = {
    "train": {
        4: ("naikkan cukup kuat", "angkat tegas", "tambah cukup banyak", "perkuat signifikan", "dorong kuat", "perbesar mantap"),
        2: ("sedikit dinaikkan", "tambah tipis", "angkat sedikit", "naikkan sedikit", "beri tambahan ringan", "dorong tipis"),
        -2: ("sedikit dikurangi", "potong tipis", "turunkan sedikit", "kurangi sedikit", "pangkas tipis", "redam ringan"),
        -4: ("kurangi cukup banyak", "potong kuat", "potong cukup dalam", "tekan lebih dalam", "pangkas signifikan", "turunkan cukup jauh"),
    },
    "validation": {
        4: ("dorong cukup tinggi", "naikkan dengan tegas", "tambah kuat", "perbesar cukup banyak"),
        2: ("beri dorongan tipis", "perkuat sedikit", "naikkan tipis", "tambah sedikit saja"),
        -2: ("redam tipis", "kurangi ringan", "pangkas sedikit", "turunkan tipis"),
        -4: ("redam cukup dalam", "pangkas tegas", "kurangi signifikan", "potong cukup kuat"),
    },
    "test": {
        4: ("angkat cukup kuat", "tingkatkan signifikan", "perbesar dengan tegas", "naikkan mantap"),
        2: ("angkat ringan", "tingkatkan tipis", "beri sedikit tambahan", "tambah ringan"),
        -2: ("tahan tipis", "turunkan ringan", "sedikit dipangkas", "kurangi tipis"),
        -4: ("potong signifikan", "turunkan cukup dalam", "kurangi cukup kuat", "redam tegas"),
    },
}

EQ_SENTENCE_FRAMES: dict[str, tuple[str, ...]] = {
    "train": (
        "{clauses}",
        "atur EQ agar {clauses}",
        "sesuaikan warna suara supaya {clauses}",
        "tolong olah tone dengan {clauses}",
        "bikin karakter mix dengan {clauses}",
        "buat {clauses}",
    ),
    "validation": (
        "bentuk karakter tonal agar {clauses}",
        "lakukan penyetelan EQ supaya {clauses}",
        "rapikan spektrum dengan {clauses}",
        "untuk karakter mix ini, {clauses}",
    ),
    "test": (
        "setel filter frekuensi supaya {clauses}",
        "hasilkan karakter suara di mana {clauses}",
        "olah keseimbangan spektrum agar {clauses}",
        "arahkan tonalitas mix dengan {clauses}",
    ),
}

_CLAUSE_JOINERS: tuple[str, ...] = (", ", ", sedangkan ", ", lalu ", ", sementara ")
_GAIN_BUCKETS_FOR_MIXED: tuple[int, ...] = (-3, -2, 0, 2, 3)


def _normalize_prompt_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _round_tau_key(tau: np.ndarray | Sequence[Sequence[float]]) -> tuple[float, ...]:
    arr = np.asarray(tau, dtype=np.float32).reshape(-1)
    return tuple(round(float(x), 2) for x in arr)


def band_delta_to_centered_tau(band_idx: int, delta_db: float) -> np.ndarray:
    """Convert a single-band adjustment into a zero-mean 3-band EQ vector."""
    raw = np.zeros(N_EQ_BANDS, dtype=np.float32)
    raw[int(band_idx)] = float(delta_db)
    centered = center_eq_bands_np(raw)
    return np.clip(centered, -4.0, 4.0).astype(np.float32)


def sample_valid_e0_db(
    active_mask: Sequence[bool] | np.ndarray,
    rng: np.random.Generator,
    *,
    tau_target: np.ndarray | None = None,
    std_db: float = 2.0,
    max_abs_e0: float = 4.5,
    max_attempts: int = 16,
) -> np.ndarray:
    """Sample a zero-mean 3-band initial EQ perturbation `(4, 3)` per active stem.

    Ensures `e* = tau_target - e0_db` remains strictly within `[EQ_MIN_DB, EQ_MAX_DB]`.
    """
    mask = np.asarray(active_mask, dtype=bool)
    if mask.shape != (4,):
        raise ValueError(f"Expected active_mask shape (4,), got {mask.shape}.")
    tau = np.zeros((4, N_EQ_BANDS), dtype=np.float32) if tau_target is None else np.asarray(tau_target, dtype=np.float32)

    last_e0 = np.zeros((4, N_EQ_BANDS), dtype=np.float32)
    for _ in range(max_attempts):
        raw = rng.normal(0.0, float(std_db), size=(4, N_EQ_BANDS)).astype(np.float32)
        centered = center_eq_bands_np(raw)
        centered = np.clip(centered, -float(max_abs_e0), float(max_abs_e0))
        centered = center_eq_bands_np(centered)
        centered[~mask] = 0.0
        last_e0 = centered.astype(np.float32)
        e_star = (tau - last_e0) * mask[:, None]
        if float(np.max(np.abs(e_star))) <= min(abs(EQ_MIN_DB), abs(EQ_MAX_DB)) - 0.1:
            return last_e0
    return np.clip(last_e0, -3.5, 3.5).astype(np.float32)


def compute_eq_targets(
    tau_target: np.ndarray | Sequence[Sequence[float]],
    e0_db: np.ndarray | Sequence[Sequence[float]],
    active_mask: Sequence[bool] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute centered, masked, clamped 3-band EQ targets `e* = tau - e0`."""
    mask = np.asarray(active_mask, dtype=bool)
    tau = center_eq_bands_np(np.asarray(tau_target, dtype=np.float32))
    e0 = center_eq_bands_np(np.asarray(e0_db, dtype=np.float32))
    tau[~mask] = 0.0
    e0[~mask] = 0.0
    eq_star = np.clip((tau - e0) * mask[:, None], EQ_MIN_DB, EQ_MAX_DB).astype(np.float32)
    return {
        "tau_target": tau.astype(np.float32),
        "e0_db": e0.astype(np.float32),
        "eq_target": eq_star,
        "active_mask": mask,
    }


def _render_neutral_gain_prompt(split: str, rng: np.random.Generator) -> str:
    stem_vocab = STEM_LABELS[split]
    level_vocab = LEVEL_PHRASES[split]
    order = [int(i) for i in rng.permutation(4)]
    n_clauses = int(rng.integers(2, 5))
    clauses = []
    for idx in order[:n_clauses]:
        s_choices = stem_vocab[STEM_NAMES[idx]]
        lvl = int(rng.choice(_GAIN_BUCKETS_FOR_MIXED))
        p_choices = level_vocab[lvl]
        s_word = s_choices[int(rng.integers(len(s_choices)))]
        p_word = p_choices[int(rng.integers(len(p_choices)))]
        clauses.append(f"{s_word} {p_word}")
    if len(clauses) == 2:
        joiner = _CLAUSE_JOINERS[int(rng.integers(len(_CLAUSE_JOINERS)))]
        body = f"{clauses[0]}{joiner}{clauses[1]}"
    else:
        tail = _CLAUSE_JOINERS[int(rng.integers(len(_CLAUSE_JOINERS)))]
        body = ", ".join(clauses[:-1]) + tail + clauses[-1]
    return body


def _render_eq_prompt_for_split(
    split: str,
    rng: np.random.Generator,
    *,
    prompt_type: str | None = None,
) -> dict[str, Any]:
    """Generate one split-isolated Indonesian EQ prompt and `(4, 3)` zero-mean `tau_target`."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split: {split!r}")

    if prompt_type is None:
        r = float(rng.random())
        if r < 0.22:
            prompt_type = "neutral_gain_only"
        elif r < 0.58:
            prompt_type = "gain_and_eq"
        else:
            prompt_type = "eq_only"

    tau = np.zeros((4, N_EQ_BANDS), dtype=np.float32)

    if prompt_type == "neutral_gain_only":
        prompt_text = _render_neutral_gain_prompt(split, rng)
        return {
            "prompt": prompt_text,
            "tau_target": tau,
            "prompt_type": "neutral_gain_only",
            "prompt_template": f"{split}_neutral_gain_only",
        }

    stem_vocab = STEM_LABELS[split]
    tone_vocab = EQ_TONE_PHRASES[split]
    band_vocab = EQ_BAND_LABELS[split]
    adj_vocab = EQ_BAND_ADJ_PHRASES[split]
    gain_vocab = LEVEL_PHRASES[split]
    frames = EQ_SENTENCE_FRAMES[split]

    n_eq_stems = int(rng.choice([1, 2, 3, 4], p=[0.20, 0.40, 0.28, 0.12]))
    chosen_stems = [int(i) for i in rng.permutation(4)[:n_eq_stems]]

    clauses: list[str] = []
    tags: list[str] = []
    for idx in chosen_stems:
        stem_name = STEM_NAMES[idx]
        s_choices = stem_vocab[stem_name]
        s_word = s_choices[int(rng.integers(len(s_choices)))]

        # 60% semantic tonal archetype, 40% explicit band boost/cut
        if float(rng.random()) < 0.60:
            tone_key = NON_NEUTRAL_TONES[int(rng.integers(len(NON_NEUTRAL_TONES)))]
            tau[idx] = np.asarray(EQ_TONE_PROFILES[tone_key], dtype=np.float32)
            t_choices = tone_vocab[tone_key]
            t_word = t_choices[int(rng.integers(len(t_choices)))]
            if prompt_type == "gain_and_eq" and float(rng.random()) < 0.65:
                lvl = int(rng.choice(_GAIN_BUCKETS_FOR_MIXED))
                g_choices = gain_vocab[lvl]
                g_word = g_choices[int(rng.integers(len(g_choices)))]
                clauses.append(f"{s_word} {g_word} dan {t_word}")
            else:
                clauses.append(f"{s_word} {t_word}")
            tags.append(f"{stem_name}:{tone_key}")
        else:
            band_idx = int(rng.integers(N_EQ_BANDS))
            delta = int(rng.choice([-4, -2, 2, 4]))
            tau[idx] = band_delta_to_centered_tau(band_idx, float(delta))
            b_choices = band_vocab[band_idx]
            a_choices = adj_vocab[delta]
            b_word = b_choices[int(rng.integers(len(b_choices)))]
            a_word = a_choices[int(rng.integers(len(a_choices)))]
            if prompt_type == "gain_and_eq" and float(rng.random()) < 0.50:
                lvl = int(rng.choice(_GAIN_BUCKETS_FOR_MIXED))
                g_choices = gain_vocab[lvl]
                g_word = g_choices[int(rng.integers(len(g_choices)))]
                clauses.append(f"{s_word} {g_word} dengan {b_word} {a_word}")
            else:
                # Vary Indonesian word order (band-first vs verb-first vs stem-first)
                style_r = float(rng.random())
                if style_r < 0.40:
                    clauses.append(f"{b_word} pada {s_word} {a_word}")
                elif style_r < 0.75:
                    clauses.append(f"{a_word} {b_word} pada {s_word}")
                else:
                    clauses.append(f"{s_word} {a_word} bagian {b_word}")
            tags.append(f"{stem_name}:b{band_idx}:{delta:+d}")

    # Optionally mention 1 untouched stem as gain-only or neutral EQ to reflect real prompts
    remaining = [i for i in range(4) if i not in chosen_stems]
    if remaining and float(rng.random()) < 0.45:
        extra_idx = remaining[int(rng.integers(len(remaining)))]
        s_choices = stem_vocab[STEM_NAMES[extra_idx]]
        s_word = s_choices[int(rng.integers(len(s_choices)))]
        if prompt_type == "gain_and_eq":
            lvl = int(rng.choice(_GAIN_BUCKETS_FOR_MIXED))
            g_choices = gain_vocab[lvl]
            g_word = g_choices[int(rng.integers(len(g_choices)))]
            clauses.append(f"{s_word} {g_word}")
        else:
            n_choices = tone_vocab["neutral"]
            n_word = n_choices[int(rng.integers(len(n_choices)))]
            clauses.append(f"{s_word} {n_word}")

    if len(clauses) == 1:
        body = clauses[0]
    elif len(clauses) == 2:
        joiner = _CLAUSE_JOINERS[int(rng.integers(len(_CLAUSE_JOINERS)))]
        body = f"{clauses[0]}{joiner}{clauses[1]}"
    else:
        tail = _CLAUSE_JOINERS[int(rng.integers(len(_CLAUSE_JOINERS)))]
        body = ", ".join(clauses[:-1]) + tail + clauses[-1]

    frame = frames[int(rng.integers(len(frames)))]
    prompt_text = frame.format(clauses=body)
    return {
        "prompt": prompt_text,
        "tau_target": tau,
        "prompt_type": prompt_type,
        "prompt_template": f"{split}_{prompt_type}",
        "eq_tags": tags,
    }


def _t(
    v: tuple[float, float, float] = (0.0, 0.0, 0.0),
    d: tuple[float, float, float] = (0.0, 0.0, 0.0),
    b: tuple[float, float, float] = (0.0, 0.0, 0.0),
    o: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    arr = np.asarray([v, d, b, o], dtype=np.float32)
    return center_eq_bands_np(arr)


def generate_human_eq_test_prompts() -> list[dict[str, Any]]:
    """Return 160 natural human-style Indonesian EQ test prompts (strictly unseen holdout).

    Covers:
    - 70 pure EQ prompts (semantic + explicit band phrasing)
    - 55 combined Gain + EQ prompts (realistic full-studio instructions)
    - 35 neutral gain-only prompts (`tau = 0` to verify zero EQ hallucination)
    """
    warm = EQ_TONE_PROFILES["warm"]
    bright = EQ_TONE_PROFILES["bright_crisp"]
    clean = EQ_TONE_PROFILES["clean_unmuddy"]
    thick = EQ_TONE_PROFILES["thick_round"]
    pres = EQ_TONE_PROFILES["vocal_presence"]
    smooth = EQ_TONE_PROFILES["smooth_soft"]
    zero = EQ_TONE_PROFILES["neutral"]

    lo_up = tuple(band_delta_to_centered_tau(0, 4.0).tolist())
    lo_slight_up = tuple(band_delta_to_centered_tau(0, 2.0).tolist())
    lo_dn = tuple(band_delta_to_centered_tau(0, -4.0).tolist())
    lo_slight_dn = tuple(band_delta_to_centered_tau(0, -2.0).tolist())
    mid_up = tuple(band_delta_to_centered_tau(1, 4.0).tolist())
    mid_slight_up = tuple(band_delta_to_centered_tau(1, 2.0).tolist())
    mid_dn = tuple(band_delta_to_centered_tau(1, -4.0).tolist())
    mid_slight_dn = tuple(band_delta_to_centered_tau(1, -2.0).tolist())
    hi_up = tuple(band_delta_to_centered_tau(2, 4.0).tolist())
    hi_slight_up = tuple(band_delta_to_centered_tau(2, 2.0).tolist())
    hi_dn = tuple(band_delta_to_centered_tau(2, -4.0).tolist())
    hi_slight_dn = tuple(band_delta_to_centered_tau(2, -2.0).tolist())

    # 35 base pure-EQ templates x 2 natural phrasing variants = 70 pure EQ prompts
    pure_eq_specs: list[tuple[str, np.ndarray]] = [
        ("bikin vokal lebih hangat dan lembut, bass bersihin biar ga mendem", _t(v=warm, b=clean)),
        ("suara penyanyi dibuat hangat, area bawah bass dirapikan supaya tidak keruh", _t(v=warm, b=clean)),
        ("vokal kasih kilau lebih cerah, drum dibikin lebih crisp", _t(v=bright, d=bright)),
        ("buat vokal lebih bening di atas dan ketukan drum terasa lebih renyah", _t(v=bright, d=bright)),
        ("bass dibikin lebih bulat tebal, gitar dan iringan dibuat lebih lembut biar ga menusuk", _t(b=thick, o=smooth)),
        ("low-end bass dipertebal berisi, sedangkan pengiring dibuat lebih halus di ujung atas", _t(b=thick, o=smooth)),
        ("vokal kurangi mendem biar bersih, drum kasih bobot lebih tebal", _t(v=clean, d=thick)),
        ("bersihkan vokal dari kesan mendem, lalu beri drum karakter yang lebih padat berisi", _t(v=clean, d=thick)),
        ("fokuskan midrange vokal biar artikulasi jelas, pengiring agak dihaluskan treblenya", _t(v=pres, o=smooth)),
        ("tegasin area tengah vokal supaya kata-kata jelas, iringan dibuat adem di nada tinggi", _t(v=pres, o=smooth)),
        ("drum dibuat lebih cerah renyah, bass tetap tebal mantap", _t(d=bright, b=thick)),
        ("angkat sisi terang pada drum dan buat bass terasa lebih penuh kokoh", _t(d=bright, b=thick)),
        ("pengiring dibuat lebih hangat, vokal dibikin lebih jernih dan terbuka", _t(v=bright, o=warm)),
        ("iringan musik beri nuansa hangat, sementara suara penyanyi dibuat lebih berkilau jernih", _t(v=bright, o=warm)),
        ("vokal jangan terlalu tajam, buat lebih halus di treble", _t(v=smooth)),
        ("redam ketajaman nada tinggi di vokal supaya lebih nyaman didengar", _t(v=smooth)),
        ("bass terasa mendem banget, bersihin biar lebih rapi dan jelas", _t(b=clean)),
        ("hilangkan kesan menggumpal di bass agar lebih bersih dan terkendali", _t(b=clean)),
        ("naikkan treble pada vokal cukup kuat supaya lebih berkilau", _t(v=hi_up)),
        ("tambah frekuensi tinggi di suara penyanyi dengan tegas biar lebih terang", _t(v=hi_up)),
        ("potong low pada vokal cukup dalam biar ga berat", _t(v=lo_dn)),
        ("kurangi area bawah vokal secara signifikan supaya lebih ringan", _t(v=lo_dn)),
        ("angkat low pada bass cukup kuat biar lebih dalam", _t(b=lo_up)),
        ("perbesar frekuensi rendah di bass dengan mantap", _t(b=lo_up)),
        ("kurangi treble pada drum sedikit saja biar simbal ga terlalu nyaring", _t(d=hi_slight_dn)),
        ("turunkan tipis bagian nada tinggi drum agar tidak menusuk telinga", _t(d=hi_slight_dn)),
        ("tambah sedikit mid pada vokal biar lebih tegas", _t(v=mid_slight_up)),
        ("angkat ringan sektor tengah vokal supaya lebih terasa", _t(v=mid_slight_up)),
        ("potong mid pada instrumen pengiring cukup kuat supaya memberi ruang", _t(o=mid_dn)),
        ("kurangi area tengah iringan secara tegas agar vokal tidak bertabrakan", _t(o=mid_dn)),
        ("tambah tipis high pada gitar dan pengiring biar lebih hidup", _t(o=hi_slight_up)),
        ("beri sedikit dorongan di nada tinggi instrumen pendukung", _t(o=hi_slight_up)),
        ("angkat low pada drum sedikit biar kick lebih terasa", _t(d=lo_slight_up)),
        ("tambah tipis area rendah drum supaya hentakan bawah lebih mantap", _t(d=lo_slight_up)),
        ("kurangi mid pada bass sedikit agar tidak terlalu ramai", _t(b=mid_slight_dn)),
        ("turunkan ringan bagian tengah bass supaya lebih rapi", _t(b=mid_slight_dn)),
        ("naikkan mid pada drum cukup kuat biar snare lebih nendang", _t(d=mid_up)),
        ("perkuat area tengah drum secara tegas untuk detail pukulan", _t(d=mid_up)),
        ("potong treble pada pengiring cukup banyak biar lebih gelap hangat", _t(o=hi_dn)),
        ("turunkan nada tinggi iringan cukup dalam agar suasana lebih kalem", _t(o=hi_dn)),
        ("kurangi low pada instrumen pengiring sedikit supaya bass lega", _t(o=lo_slight_dn)),
        ("pangkas tipis frekuensi rendah di pengiring biar tidak bentrok dengan bass", _t(o=lo_slight_dn)),
        ("tambah sedikit low pada vokal biar terasa lebih penuh", _t(v=lo_slight_up)),
        ("beri dorongan ringan di area bawah vokal untuk bobot suara", _t(v=lo_slight_up)),
        ("vokal dibuat bersih tidak mendem, drum lebih cerah, bass lebih bulat", _t(v=clean, d=bright, b=thick)),
        ("rapikan vokal dari kesan keruh, buat drum lebih crisp, dan tebalkan bass", _t(v=clean, d=bright, b=thick)),
        ("semua instrumen pengiring dibuat bersih, vokal hangat, drum lebih lembut", _t(v=warm, d=smooth, o=clean)),
        ("vokal diberi rasa hangat, ketukan drum dihaluskan atasnya, pengiring dibersihkan", _t(v=warm, d=smooth, o=clean)),
        ("bass dibikin lebih hangat, vokal diperjelas mid-nya, drum dikurangi mendemnya", _t(v=pres, d=clean, b=warm)),
        ("pertegas midrange vokal, bersihkan area keruh drum, dan hangatkan bass", _t(v=pres, d=clean, b=warm)),
        ("naikkan high pada drum cukup kuat dan potong low pada pengiring cukup dalam", _t(d=hi_up, o=lo_dn)),
        ("perkuat treble drum dengan jelas sambil pangkas kuat frekuensi rendah iringan", _t(d=hi_up, o=lo_dn)),
        ("angkat mid pada vokal kuat dan kurangi mid pada pengiring cukup banyak", _t(v=mid_up, o=mid_dn)),
        ("dorong bagian tengah vokal cukup tinggi lalu tekan area tengah instrumen lain", _t(v=mid_up, o=mid_dn)),
        ("bass potong high cukup dalam, vokal tambah tipis treble", _t(v=hi_slight_up, b=hi_dn)),
        ("redam kuat sisi atas bass sementara suara penyanyi diberi sedikit kilau high", _t(v=hi_slight_up, b=hi_dn)),
        ("drum dibuat lebih halus di atas, bass dibuat lebih bulat tebal", _t(d=smooth, b=thick)),
        ("perhalus sisi treble drum dan buat bass terdengar lebih kokoh penuh", _t(d=smooth, b=thick)),
        ("vokal dibuat sangat jernih cerah, pengiring dibuat lebih bersih tanpa mendem", _t(v=bright, o=clean)),
        ("buat vokal berkilau bening serta bersihkan instrumen pengiring dari kesan berat", _t(v=bright, o=clean)),
        ("potong low pada drum cukup banyak dan naikkan high pada vokal cukup kuat", _t(v=hi_up, d=lo_dn)),
        ("kurangi signifikan sisi bawah drum, lalu angkat tegas treble vokal", _t(v=hi_up, d=lo_dn)),
        ("tambah tipis low pada bass dan potong tipis treble pada vokal", _t(v=hi_slight_dn, b=lo_slight_up)),
        ("dorong sedikit area bawah bass sambil haluskan ringan ujung atas vokal", _t(v=hi_slight_dn, b=lo_slight_up)),
        ("pengiring dibuat lebih cerah jernih, vokal lebih hadir di midrange", _t(v=pres, o=bright)),
        ("angkat kesan terang di iringan musik dan pertegas kejelasan tengah vokal", _t(v=pres, o=bright)),
        ("drum dibuat hangat penuh, bass dibersihkan dari keruh, vokal netral saja", _t(v=zero, d=warm, b=clean)),
        ("hangatkan karakter drum, bersihkan bass biar tidak mendem, vokal dibiarkan alami", _t(v=zero, d=warm, b=clean)),
        ("biarkan EQ semua stem tetap rata natural tanpa perubahan warna suara", _t()),
        ("jangan ubah tonalitas vokal, drum, bass, maupun pengiring, jaga tetap netral", _t()),
    ]

    # 55 realistic combined Gain + EQ prompts
    combined_specs: list[tuple[str, np.ndarray]] = [
        ("vokal paling menonjol dan hangat, bass agak mundur tapi tetap bersih tidak mendem", _t(v=warm, b=clean)),
        ("suara penyanyi dibuat paling depan dengan rasa hangat, drum mundur sedikit dan lebih lembut", _t(v=warm, d=smooth)),
        ("tonjolkan vokal lebih maju serta jernih, pengiring mundur dan lebih halus di atas", _t(v=bright, o=smooth)),
        ("buat drum lebih maju dan crisp, bass sedikit naik serta bulat tebal", _t(d=bright, b=thick)),
        ("vokal agak mundur, instrumen pengiring dominan dan lebih cerah berkilau", _t(o=bright)),
        ("bass dibuat paling kuat dan penuh tebal, vokal tetap jelas di midrange", _t(v=pres, b=thick)),
        ("ketukan drum dikurangi levelnya dan dihaluskan treblenya, vokal maju dengan kesan hangat", _t(v=warm, d=smooth)),
        ("vokal maju sedikit sambil bersihkan mendemnya, drum seimbang dan lebih terang", _t(v=clean, d=bright)),
        ("iringan musik diturunkan biar rapi dan potong mid-nya cukup kuat, vokal naik di depan", _t(o=mid_dn)),
        ("buat vokal dan drum sama-sama bertenaga, vokal tambah tipis high dan drum tambah tipis low", _t(v=hi_slight_up, d=lo_slight_up)),
        ("bass diturunkan sedikit dan kurangi area mendemnya, vokal maju lebih jernih", _t(v=bright, b=clean)),
        ("vokal paling depan dengan artikulasi tengah tegas, bass seimbang dan hangat", _t(v=pres, b=warm)),
        ("drum paling menonjol dengan karakter tebal padat, pengiring mundur dan bersih", _t(d=thick, o=clean)),
        ("vokal lebih lembut di belakang tapi tetap hangat, instrumen pengiring maju lebih cerah", _t(v=warm, o=bright)),
        ("angkat level bass dan naikkan low-nya cukup kuat, drum agak mundur", _t(b=lo_up)),
        ("vokal dibuat lebih maju, potong low vokal cukup dalam biar bersih dari gumaman", _t(v=lo_dn)),
        ("drum lebih dominan di depan, naikkan treble drum cukup kuat supaya simbal hidup", _t(d=hi_up)),
        ("pengiring agak ditahan ke belakang, kurangi sedikit frekuensi rendahnya biar tidak bentrok", _t(o=lo_slight_dn)),
        ("suara penyanyi paling utama dan tidak tajam di atas, bass agak turun", _t(v=smooth)),
        ("bass lebih maju dan berkarakter hangat, ketukan drum seimbang tapi lebih crisp", _t(d=bright, b=warm)),
        ("vokal naik tipis dan diberi sedikit dorongan mid, pengiring diturunkan sedikit", _t(v=mid_slight_up)),
        ("drum agak mundur tapi mid-nya dinaikkan cukup kuat supaya snare tetap jelas", _t(d=mid_up)),
        ("vokal paling menonjol dan bersih, bass mundur dengan treble dipotong kuat", _t(v=clean, b=hi_dn)),
        ("buat semua stem seimbang secara volume, tetapi vokal dibuat hangat dan drum lebih cerah", _t(v=warm, d=bright)),
        ("jaga level tetap natural, hanya bersihkan bass dari mendem dan haluskan treble pengiring", _t(b=clean, o=smooth)),
        ("vokal sedikit diangkat dan dibuat lebih berkilau, bass dikurangi sedikit mid-nya", _t(v=bright, b=mid_slight_dn)),
        ("instrumen pengiring lebih maju dan terasa hangat, vokal agak mundur serta lembut", _t(v=smooth, o=warm)),
        ("drum dan bass diperkuat bersama, drum lebih bersih dan bass lebih tebal bulat", _t(d=clean, b=thick)),
        ("vokal dominan utama dengan treble diangkat tegas, pengiring mundur jauh", _t(v=hi_up)),
        ("turunkan volume drum cukup jauh, lalu haluskan sisi atasnya agar terasa intim", _t(d=smooth)),
        ("angkat pengiring lebih ke depan dengan sedikit tambahan treble, vokal seimbang", _t(o=hi_slight_up)),
        ("vokal maju hangat, drum mundur bersih, bass seimbang bulat", _t(v=warm, d=clean, b=thick)),
        ("vokal mundur lembut, drum maju crisp, bass maju tebal", _t(v=smooth, d=bright, b=thick)),
        ("suara penyanyi paling jelas di depan dan fokus mid, iringan dikecilkan serta dipotong treblenya", _t(v=pres, o=hi_dn)),
        ("bass paling dominan di bawah dengan tambahan low tipis, drum agak mundur", _t(b=lo_slight_up)),
        ("vokal maju dan sedikit ditambah low agar berisi, drum seimbang", _t(v=lo_slight_up)),
        ("kurangi volume bass sedikit sambil potong low-nya cukup kuat biar mix terasa ringan", _t(b=lo_dn)),
        ("vokal sangat menonjol di depan dan dikurangi tipis treblenya agar tidak menusuk", _t(v=hi_slight_dn)),
        ("drum maju bertenaga dengan low sedikit dipangkas, bass naik mantap", _t(d=lo_slight_dn)),
        ("pengiring agak maju dan lebih bersih tanpa mendem, vokal seimbang hangat", _t(v=warm, o=clean)),
        ("vokal paling menonjol, tambah mid cukup kuat, pengiring diturunkan", _t(v=mid_up)),
        ("bass ditahan mundur, drum maju dan kurangi sedikit treblenya", _t(d=hi_slight_dn)),
        ("vokal seimbang natural tapi lebih cerah, bass agak maju dan bersih", _t(v=bright, b=clean)),
        ("buat drum paling depan dan hangat, vokal agak turun", _t(d=warm)),
        ("pengiring paling menonjol dengan karakter tebal berisi, vokal mundur", _t(o=thick)),
        ("suara penyanyi lebih maju dan jernih, ketukan drum mundur, bass seimbang hangat", _t(v=bright, b=warm)),
        ("drum lebih terasa di depan dan tidak mendem, pengiring lebih pelan serta lembut", _t(d=clean, o=smooth)),
        ("vokal sedikit naik dan bersihkan area bawahnya, bass tetap bulat", _t(v=clean, b=thick)),
        ("tonjolkan vokal di depan dengan mid tegas, kurangi mid pengiring sedikit", _t(v=pres, o=mid_slight_dn)),
        ("buat mix intim dengan vokal maju hangat, drum jauh di belakang dan lembut", _t(v=warm, d=smooth)),
        ("bass maju dan dikurangi tipis high-nya, drum seimbang lebih crisp", _t(d=bright, b=hi_slight_dn)),
        ("vokal paling depan, pengiring agak mundur dan dipotong kuat low-nya", _t(o=lo_dn)),
        ("drum naik sedikit dengan treble diperkuat tegas, vokal tetap hangat", _t(v=warm, d=hi_up)),
        ("vokal dan bass maju bersama, vokal lebih bersih dan bass lebih padat penuh", _t(v=clean, b=thick)),
        ("iringan musik lebih ke permukaan dengan nuansa jernih, drum agak mundur dan hangat", _t(d=warm, o=bright)),
    ]

    # 35 pure neutral gain-only prompts (zero EQ intent -> tau = 0)
    neutral_prompts: list[str] = [
        "vokal paling menonjol, bass agak mundur, drum seimbang",
        "buat drum lebih maju, bass sedikit lebih maju, instrumen pengiring lebih mundur",
        "instrumen pengiring paling menonjol di depan, vokal agak mundur, drum dan bass seimbang",
        "jaga seluruh elemen vokal, drum, bass, dan instrumen pengiring agar seimbang natural",
        "tonjolkan bass paling dominan, drum sedikit lebih terasa, instrumen pengiring lebih pelan",
        "buat vokal dan drum sama-sama maju bertenaga, bass sedikit turun, pengiring tetap rapi",
        "suara penyanyi paling di depan, iringan agak ditahan ke belakang",
        "naikkan volume drum sedikit, turunkan vokal agak mundur",
        "kecilkan bass cukup banyak dan angkat instrumen pengiring lebih terasa",
        "fokuskan level pada vokal utama, sisanya dibuat proporsional",
        "drum mundur jauh di latar, vokal maju dominan",
        "buat keseimbangan rata untuk semua trek tanpa ada yang terlalu keras",
        "bass dan drum dibuat lebih ke depan, vokal agak diturunkan sedikit",
        "iringan musik dibuat lebih pelan agar vokal lebih mudah terdengar",
        "angkat level vokal sedikit saja, drum dan bass biarkan stabil",
        "turunkan ketukan drum agak banyak, naikkan gitar pengiring tipis",
        "vokal dominan utama, bass seimbang, pengiring mundur ke belakang",
        "perbesar porsi bass di campuran, kecilkan drum dan iringan",
        "semua stem diatur natural dan seimbang tanpa penonjolan khusus",
        "suara vokal lebih kuat, ritme drum agak diredam ke belakang",
        "majukan instrumen pendukung lebih jelas, vokal ditarik mundur",
        "buat drum paling keras di depan, vokal dan bass tetap wajar",
        "vokal dan iringan seimbang di depan, bass agak dikecilkan",
        "kecilkan volume vokal sedikit, tonjolkan alunan bass",
        "drum agak ditahan, bass sedikit diangkat, vokal tetap utama",
        "campuran dibuat rapi dengan vokal lebih maju dan pengiring lebih pelan",
        "angkat drum cukup tinggi dan turunkan pengiring jauh di latar belakang",
        "bass agak mundur, vokal naik tipis, drum seimbang",
        "jaga posisi vokal, drum, bass, dan iringan tetap seimbang di tengah",
        "buat vokal sangat maju di depan sementara bass dan drum dikurangi levelnya",
        "instrumen lain lebih menonjol, drum agak pelan, vokal netral",
        "turunkan bass dan pengiring sedikit, utamakan suara penyanyi",
        "perkuat kehadiran volume drum dan bass secara seimbang",
        "vokal diturunkan tipis, drum dinaikkan tipis, sisanya proporsional",
        "atur volume keseluruhan agar setiap elemen terdengar berimbang",
    ]

    records: list[dict[str, Any]] = []
    for idx, (prompt, tau) in enumerate(pure_eq_specs, start=1):
        records.append(
            {
                "prompt": prompt,
                "tau_target": tau.astype(np.float32),
                "prompt_type": "eq_only",
                "prompt_template": f"human_eq_only_{idx:03d}",
            }
        )
    for idx, (prompt, tau) in enumerate(combined_specs, start=1):
        records.append(
            {
                "prompt": prompt,
                "tau_target": tau.astype(np.float32),
                "prompt_type": "gain_and_eq",
                "prompt_template": f"human_gain_eq_{idx:03d}",
            }
        )
    for idx, prompt in enumerate(neutral_prompts, start=1):
        records.append(
            {
                "prompt": prompt,
                "tau_target": np.zeros((4, N_EQ_BANDS), dtype=np.float32),
                "prompt_type": "neutral_gain_only",
                "prompt_template": f"human_neutral_{idx:03d}",
            }
        )
    return records


@dataclass(frozen=True)
class EQHoldoutGuard:
    """Immutable guard rejecting train-augmented EQ prompts overlapping any holdout split."""

    forbidden_prompts: frozenset[str]
    forbidden_tau_keys: frozenset[tuple[float, ...]]

    @classmethod
    def from_records(
        cls,
        *,
        train_records: Sequence[Mapping[str, Any]],
        holdout_record_groups: Sequence[Sequence[Mapping[str, Any]]],
    ) -> "EQHoldoutGuard":
        train_keys = {_round_tau_key(r["tau_target"]) for r in train_records}
        forbidden_prompts: set[str] = set()
        forbidden_tau: set[tuple[float, ...]] = set()
        zero_key = _round_tau_key(np.zeros((4, N_EQ_BANDS), dtype=np.float32))

        for group in holdout_record_groups:
            for row in group:
                forbidden_prompts.add(_normalize_prompt_key(str(row["prompt"])))
                tk = _round_tau_key(row["tau_target"])
                if tk != zero_key and tk not in train_keys:
                    forbidden_tau.add(tk)

        return cls(
            forbidden_prompts=frozenset(forbidden_prompts),
            forbidden_tau_keys=frozenset(forbidden_tau),
        )


def generate_compositional_train_eq_prompt(
    rng: np.random.Generator,
    guard: EQHoldoutGuard | None = None,
    *,
    max_attempts: int = 32,
) -> dict[str, Any]:
    """Generate a leak-free compositional Indonesian EQ training prompt guarded by `EQHoldoutGuard`."""
    for _ in range(max_attempts):
        sample = _render_eq_prompt_for_split("train", rng)
        p_key = _normalize_prompt_key(str(sample["prompt"]))
        t_key = _round_tau_key(sample["tau_target"])
        if guard is not None:
            if p_key in guard.forbidden_prompts:
                continue
            if sample["prompt_type"] != "neutral_gain_only" and t_key in guard.forbidden_tau_keys:
                continue
        sample["prompt_template"] = f"train_eq_aug_{sample['prompt_type']}"
        return sample
    # Safe neutral fallback if guard was unexpectedly dense
    return {
        "prompt": "atur EQ agar vokal tone netral, drum warna suara natural",
        "tau_target": np.zeros((4, N_EQ_BANDS), dtype=np.float32),
        "prompt_type": "neutral_gain_only",
        "prompt_template": "train_eq_aug_fallback",
    }


def build_eq_split_records(
    base_records: Sequence[Mapping[str, Any]],
    split: str,
    *,
    seed: int = 2026,
    human_prompts: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Create deterministic EQ dataset records inheriting exact song/excerpt splits from base manifests.

    When `human_prompts` is provided (for `test_human_eq`), pairs each natural human EQ prompt
    with a distinct excerpt from `base_records` (50 unseen test songs).
    """
    rng = np.random.default_rng(int(seed))
    out: list[dict[str, Any]] = []

    if human_prompts is not None:
        # Deduplicate excerpts from base_records so human prompts span across all 50 test songs
        unique_excerpts: list[Mapping[str, Any]] = []
        seen_ap: set[str] = set()
        for rec in base_records:
            ap = str(rec["audio_path"])
            if ap not in seen_ap:
                seen_ap.add(ap)
                unique_excerpts.append(rec)
        if not unique_excerpts:
            raise ValueError("base_records must contain at least one excerpt for test_human_eq.")

        for idx, hp in enumerate(human_prompts):
            ex = unique_excerpts[(idx * 3) % len(unique_excerpts)]
            mask = np.asarray(ex.get("active_mask", [True] * 4), dtype=bool)
            tau = np.asarray(hp["tau_target"], dtype=np.float32)
            e0 = sample_valid_e0_db(mask, rng, tau_target=tau)
            targets = compute_eq_targets(tau, e0, mask)
            out.append(
                {
                    "id": f"eq_human_{idx + 1:04d}",
                    "song": str(ex["song"]),
                    "artist": str(ex.get("artist", "")),
                    "split": "test_human_eq",
                    "audio_path": str(ex["audio_path"]),
                    "active_mask": [bool(x) for x in mask],
                    "prompt": str(hp["prompt"]),
                    "prompt_type": str(hp["prompt_type"]),
                    "prompt_template": str(hp["prompt_template"]),
                    "tau_target": targets["tau_target"].tolist(),
                    "e0_db": targets["e0_db"].tolist(),
                    "eq_target": targets["eq_target"].tolist(),
                }
            )
        return out

    vocab_split = "test" if split.startswith("test") else split
    for idx, rec in enumerate(base_records):
        mask = np.asarray(rec.get("active_mask", [True] * 4), dtype=bool)
        sample = _render_eq_prompt_for_split(vocab_split, rng)
        tau = np.asarray(sample["tau_target"], dtype=np.float32)
        e0 = sample_valid_e0_db(mask, rng, tau_target=tau)
        targets = compute_eq_targets(tau, e0, mask)
        out.append(
            {
                "id": f"eq_{split}_{idx + 1:05d}",
                "song": str(rec["song"]),
                "artist": str(rec.get("artist", "")),
                "split": split,
                "audio_path": str(rec["audio_path"]),
                "active_mask": [bool(x) for x in mask],
                "prompt": str(sample["prompt"]),
                "prompt_type": str(sample["prompt_type"]),
                "prompt_template": str(sample["prompt_template"]),
                "tau_target": targets["tau_target"].tolist(),
                "e0_db": targets["e0_db"].tolist(),
                "eq_target": targets["eq_target"].tolist(),
            }
        )
    return out


# --- Deterministic Indonesian Rule-Based EQ Parser (Baseline & Fallback) ---

_STEM_PATTERNS: dict[int, tuple[str, ...]] = {
    0: ("vokal", "penyanyi", "nyanyian", "suara utama", "lead"),
    1: ("drum", "ketukan", "perkusi", "ritme", "beat", "snare", "kick", "simbal"),
    2: ("bass", "low-end bass", "lini bass", "alunan bass"),
    3: ("pengiring", "iringan", "instrumen lain", "instrumen pendukung", "gitar", "harmoni", "melodi"),
}

_TONE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("clean_unmuddy", ("mendem", "keruh", "menggumpal", "mengendap", "bersih", "rapi tanpa keruh")),
    ("warm", ("hangat", "warm", "menghangat")),
    ("bright_crisp", ("cerah", "jernih", "crisp", "berkilau", "renyah", "terang", "bening", "mengilap")),
    ("thick_round", ("tebal", "bulat", "padat", "berisi", "kokoh", "gemuk", "nendang di bawah")),
    ("vocal_presence", ("hadir di tengah", "fokus di mid", "artikulasi", "midrange", "rentang tengah", "pusat suara", "fokus mid", "mid tegas")),
    ("smooth_soft", ("lembut", "halus", "tidak tajam", "tidak menusuk", "teduh", "empuk", "kalem", "jinak")),
)

_BAND_KEYWORDS: dict[int, tuple[str, ...]] = {
    0: ("low", "frekuensi rendah", "area bawah", "nada rendah", "sisi bawah", "spektrum bawah", "pita rendah", "sub-low"),
    1: ("mid", "midrange", "area tengah", "frekuensi tengah", "bagian tengah", "sektor tengah", "spektrum tengah", "pita midrange"),
    2: ("high", "treble", "frekuensi tinggi", "nada tinggi", "sisi atas", "ujung atas", "spektrum atas", "wilayah atas", "pita high"),
}

_BOOST_WORDS: tuple[str, ...] = ("naikkan", "angkat", "tambah", "dorong", "perkuat", "perbesar", "besarkan", "tingkatkan")
_CUT_WORDS: tuple[str, ...] = ("kurangi", "potong", "turunkan", "tekan", "redam", "pangkas", "kecilkan", "tahan")
_MILD_WORDS: tuple[str, ...] = ("sedikit", "tipis", "ringan", "halus")


def parse_prompt_to_eq_db(prompt: str) -> dict[str, Any]:
    """Parse an Indonesian mixing prompt into deterministic `(4, 3)` zero-mean EQ targets (dB).

    Serves both as an interpretable non-neural baseline in evaluation and as a fallback parser.
    """
    text = str(prompt).casefold()
    clauses = [c.strip() for c in re.split(r"[,;.]|\bsedangkan\b|\bsementara\b|\blalu\b|\bsambil\b", text) if c.strip()]
    tau = np.zeros((4, N_EQ_BANDS), dtype=np.float32)

    for clause in clauses:
        matched_stems = [
            idx
            for idx, kws in _STEM_PATTERNS.items()
            if any(kw in clause for kw in kws)
        ]
        if not matched_stems:
            continue

        # Check explicit neutral disclaimer in clause
        if any(nw in clause for nw in ("netral", "tetap rata", "biarkan alami", "tidak perlu ubah eq", "tanpa ubah")):
            continue

        # 1) Check explicit band boost/cut first
        matched_band: int | None = None
        for b_idx, b_kws in _BAND_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", clause) for kw in b_kws):
                matched_band = b_idx
                break

        has_boost = any(w in clause for w in _BOOST_WORDS)
        has_cut = any(w in clause for w in _CUT_WORDS)
        is_mild = any(w in clause for w in _MILD_WORDS)

        if matched_band is not None and (has_boost or has_cut):
            mag = 2.0 if is_mild else 4.0
            delta = -mag if has_cut and not has_boost else mag
            vec = band_delta_to_centered_tau(matched_band, delta)
            for s_idx in matched_stems:
                tau[s_idx] = vec
            continue

        # 2) Otherwise check semantic tonal keywords
        for tone_key, t_kws in _TONE_KEYWORDS:
            if any(kw in clause for kw in t_kws):
                vec = np.asarray(EQ_TONE_PROFILES[tone_key], dtype=np.float32)
                for s_idx in matched_stems:
                    tau[s_idx] = vec
                break

    tau = center_eq_bands_np(tau)
    return {
        "tau_target": tau.astype(np.float32),
        "eq_db": {
            name: {
                "low": round(float(tau[i, 0]), 3),
                "mid": round(float(tau[i, 1]), 3),
                "high": round(float(tau[i, 2]), 3),
            }
            for i, name in enumerate(STEM_NAMES)
        },
    }
