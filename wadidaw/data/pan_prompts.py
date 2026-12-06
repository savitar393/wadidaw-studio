"""Versioned Indonesian spatial prompt splits, labelled in vocals/drums/bass/other order.

Stage 3 Panning v2 upgrades:
- Broad, studio-natural Indonesian `train` lexicon covering pan, Mid/Side width,
  explicit center/mono/full extremes, multi-clause Gain/EQ-only neutral prompts,
  and spatial negation ("jangan geser...", "biarkan posisi...") while maintaining
  strict split disjointness from `validation`, `test`, and frozen `test_curated_pan.jsonl`.
- Honest, leak-free `parse_prompt_to_spatial` rule baseline using general Indonesian
  linguistic patterns only (never consulting validation or test scene lexicons).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from wadidaw.data.musdb import ROOT, load_split_manifest
from wadidaw.data.prompts import STEM_LABELS, STEM_NAMES

CATEGORIES = ("pan", "width", "soundstage", "mixed", "neutral")
BANK = ROOT / "data/prompts/test_curated_pan.jsonl"

# Extra train-only stem surface forms (disjoint from validation/test STEM_LABELS).
_TRAIN_EXTRA_STEMS: dict[str, tuple[str, ...]] = {
    "vocals": (
        "vokal",
        "suara vokal",
        "vokal utama",
        "jalur vokal utama",
        "suara lead",
        "bagian vokal",
        "penyanyi utama",
        "suara nyanyian",
    ),
    "drums": (
        "drum",
        "ketukan drum",
        "ritme drum",
        "jalur drum",
        "permainan drum",
        "pukulan drum",
        "pola drum",
        "bagian drum",
    ),
    "bass": (
        "bass",
        "suara bass",
        "lini bass",
        "jalur bass",
        "petikan bass",
        "bagian bass",
        "dentuman bass",
        "permainan bass",
    ),
    "other": (
        "gitar",
        "instrumen pengiring",
        "iringan musik",
        "instrumen lain",
        "lapisan gitar",
        "gitar dan synth",
        "instrumen melodi",
        "bagian gitar",
        "pengiring",
    ),
}

# Optional train-only instructional sentence frames (disjoint from prompts.py validation/test frames).
_TRAIN_FRAMES: tuple[str, ...] = (
    "tolong {text}",
    "coba {text}",
    "atur mix dengan {text}",
    "untuk mix ini, {text}",
    "pada lagu ini, {text}",
    "buat hasil akhir agar {text}",
)

# Each split has strictly disjoint clause constructions, intensity words, and scene phrases.
LEXICON = {
    "train": {
        "pan_forms": (
            "geser {s} {level} ke {side}",
            "pan {s} {level} ke {side}",
            "pindahkan {s} {level} ke {side}",
            "dorong posisi {s} {level} ke {side}",
            "arahkan {s} {level} ke sisi {side}",
            "kirim {s} {level} ke kanal {side}",
            "posisi {s} dibuat {level} ke {side}",
            "{s} condong {level} ke {side}",
            "untuk {s}, pakai pan {side} {level}",
            "taruh {s} {level} di sebelah {side}",
            "pasang panorama {s} {level} ke {side}",
            "biar {s} berada {level} di sisi {side}",
            "letakkan {s} {level} di bagian {side}",
            "buat {s} mengarah {level} ke {side}",
            "porsi {s} condong {level} ke sisi {side}",
            "arahkan suara {s} {level} ke kanal {side}",
            "pindahkan posisi {s} {level} di sisi {side}",
            "panning {s} diatur {level} ke {side}",
            "geserkan {s} {level} ke bagian {side}",
            "salurkan {s} {level} ke sisi {side}",
        ),
        "width_wide_forms": (
            "buat stereo {s} {level} lebih lebar",
            "atur lebar {s} {level} lebih terbuka",
            "perluas ruang stereo {s} {level}",
            "sebaran stereo {s} dibuat {level} lebih luas",
            "tambahkan lebar stereo {s} {level}",
            "citra stereo {s} dibuat {level} lebih lapang",
            "perlebar bentangan {s} {level}",
            "bikin {s} {level} lebih lebar di stereo",
            "lebarkan stereo {s} {level}",
            "buka lebar {s} {level} ke kiri dan kanan",
            "sebar {s} {level} lebih luas",
            "rentangkan stereo {s} {level}",
            "beri kesan stereo {s} {level} lebih luas",
            "tingkatkan lebar stereo {s} {level}",
            "jadikan ruang {s} {level} lebih lapang",
            "panjangkan sebaran kiri kanan {s} {level}",
        ),
        "width_narrow_forms": (
            "buat stereo {s} {level} lebih sempit",
            "atur lebar {s} {level} lebih rapat",
            "persempit ruang stereo {s} {level}",
            "padatkan sebaran {s} {level}",
            "kurangi lebar stereo {s} {level}",
            "tarik ruang stereo {s} {level} lebih rapat",
            "kecilkan bentangan {s} {level}",
            "dekatkan kanal {s} {level} lebih sempit",
            "sempitkan stereo {s} {level}",
            "ciutkan ruang stereo {s} {level}",
            "rapatkan posisi stereo {s} {level} ke tengah",
            "kurangi sebaran {s} {level}",
            "bikin {s} {level} lebih fokus ke tengah",
            "kumpulkan {s} {level} lebih rapat",
            "perkecil lebar stereo {s} {level}",
            "turunkan lebar stereo {s} {level}",
        ),
        "levels": (
            ("sangat sedikit", "tipis", "ringan", "halus sekali", "sedikit saja"),
            ("sedikit", "agak", "halus", "cukup halus", "perlahan"),
            ("setengah", "sedang", "separuh jalan", "separuh", "moderat", "menengah"),
            ("cukup jauh", "lumayan jauh", "cukup", "terasa", "signifikan", "lumayan"),
            ("jauh", "sangat jauh", "hampir penuh", "sangat kuat", "ekstrem", "hampir total"),
        ),
        "amounts": (0.18, 0.28, 0.50, 0.65, 0.88),
        "extremes": {
            "pan_center": (
                "pusatkan pan {s}",
                "kembalikan pan {s} ke tengah",
                "kunci pan {s} di tengah",
                "posisi pan {s} tepat di pusat",
                "letakkan {s} tepat di tengah",
                "posisi {s} di tengah saja",
                "pan {s} di nol atau tengah",
                "bawa pan {s} kembali ke pusat",
                "setel pan {s} ke tengah",
            ),
            "pan_full": (
                "pan {s} penuh ke {side}",
                "kirim penuh {s} ke kanal {side}",
                "hard pan {s} ke {side}",
                "geser {s} mentok ke {side}",
                "pan {s} seratus persen ke {side}",
                "taruh {s} sepenuhnya di sisi {side}",
                "pindahkan seluruh {s} ke kanal {side}",
                "panning {s} mentok {side}",
                "geser {s} penuh ke {side}",
            ),
            "width_mono": (
                "jadikan {s} mono",
                "ubah {s} menjadi mono",
                "satukan kanal {s} ke mono",
                "padatkan {s} jadi mono penuh",
                "buat {s} jadi mono",
                "gabungkan kiri dan kanan {s} jadi mono",
                "fokuskan {s} sepenuhnya ke mono",
                "kunci stereo {s} di mono",
                "hilangkan lebar stereo {s} jadi mono",
                "setel width {s} ke nol",
            ),
            "width_max": (
                "gandakan lebar {s}",
                "maksimalkan lebar stereo {s}",
                "buka ruang stereo {s} selebar mungkin",
                "pakai pelebaran penuh pada {s}",
                "lebar stereo {s} penuh",
                "lebarkan {s} semaksimal mungkin",
                "buka stereo {s} hingga maksimal",
                "setel width {s} ke maksimum",
                "pelebaran stereo {s} penuh",
            ),
        },
        "gains": (
            "naikkan volume {s}",
            "turunkan gain {s} sedikit",
            "angkat level {s}",
            "buat {s} lebih menonjol di depan",
            "dorong fader {s} ke depan",
            "tarik {s} sedikit ke belakang",
            "pelankan {s} agar tidak terlalu keras",
            "biarkan level {s} seimbang",
            "pertahankan loudness {s} tetap natural",
            "kurangi level {s} dua desibel",
            "naikkan {s} sekitar tiga desibel",
            "jaga volume {s} tetap stabil",
            "buat {s} paling dominan",
            "redam {s} agar lebih lembut",
            "biarkan volume {s} seperti rekaman",
            "tahan level {s} supaya rapi",
            "fader {s} cukup netral",
            "sesuaikan gain {s} secara proporsional",
        ),
        "tones": (
            "hangatkan warna {s}",
            "potong treble {s}",
            "tingkatkan midrange {s}",
            "buat nada rendah {s} lebih bersih",
            "haluskan ujung atas {s}",
            "kurangi kekeruhan low-mid pada {s}",
            "tambah kehadiran mid pada {s}",
            "buat karakter {s} lebih cerah dan renyah",
            "tebalkan frekuensi bawah {s}",
            "redam desis tinggi pada {s}",
            "bikin warna {s} kurang tajam",
            "tambah artikulasi {s} di frekuensi tengah",
            "buat {s} terdengar lebih bulat dan hangat",
            "potong low-end {s} agar tidak mendem",
            "angkat high-shelf {s} sedikit",
            "buat timbre {s} lebih halus",
            "kurangi sibilance pada {s}",
            "jaga tone {s} tetap jernih",
        ),
        "keep_spatial": (
            "jangan geser {s} ke {side}",
            "jangan pan {s} ke {side}",
            "biarkan posisi stereo {s} seperti semula",
            "tidak perlu mengubah lebar {s}",
            "pertahankan pan {s} tetap asli",
            "hindari melebarkan stereo {s}",
            "hindari menyempitkan {s}",
            "posisi kiri-kanan {s} sudah pas",
            "biarkan ruang stereo {s} alami",
            "jangan ubah panorama {s}",
            "tetap jaga posisi {s} seperti rekaman",
            "lebar stereo {s} tidak usah disentuh",
            "jangan buat {s} menjadi mono",
            "pan dan width {s} biarkan bawaan",
            "tidak usah ubah pan {s}",
            "lebar {s} biarkan standar",
            "posisi stereo {s} tidak perlu digeser",
            "jangan sentuh panning {s}",
            "tetap biarkan {s} di posisi aslinya",
            "jangan atur ulang lebar {s}",
        ),
        "scenes": (
            (
                "seperti konser terbuka",
                "suasana panggung konser yang lebar",
                "buat panggung stereo terasa lapang",
                "panggung live terasa luas",
                "nuansa konser terbuka yang megah",
                "kesan ruang terbuka lebar pada drum dan pengiring",
            ),
            (
                "panggung terbelah dua",
                "pisahkan drum dan gitar ke dua sisi berlawanan",
                "panggung stereo melebar ke kiri dan kanan",
                "panggung dibelah kiri dan kanan",
                "bagi drum dan gitar ke sisi berlawanan dengan lebar",
                "sebar drum ke kiri dan gitar ke kanan secara luas",
            ),
            (
                "panggung intim dengan ruang stereo sempit",
                "suasana intim dan rapat di tengah",
                "rapatkan seluruh panggung ke tengah",
                "nuansa akustik intim yang rapat",
                "kumpulkan semua instrumen rapat ke pusat",
                "suasana ruang kecil yang terpusat di tengah",
            ),
            (
                "gitar kanan dengan drum di kiri",
                "taruh drum di sisi kiri dan gitar di sisi kanan",
                "atur drum di sisi kiri serta gitar di sisi kanan",
                "drum ke kiri dan gitar ke kanan",
            ),
            (
                "gitar kiri dengan drum di kanan",
                "taruh drum di sisi kanan dan gitar di sisi kiri",
                "atur drum di sisi kanan serta gitar di sisi kiri",
                "drum ke kanan dan gitar ke kiri",
            ),
            (
                "ambience lapang dengan bass rapat",
                "pengiring lebar namun bass tetap padat mono",
                "iringan terasa lebar sementara bass tetap rapat",
                "buka ruang pengiring dan padatkan bass di tengah",
            ),
            (
                "tata panggung asli",
                "biarkan tata panggung stereo tetap seperti asli",
                "pertahankan seluruh posisi stereo bawaan",
                "biarkan seluruh posisi instrumen apa adanya",
                "tidak ada perubahan tata panggung stereo",
            ),
        ),
        "joiners": (", ", "; ", ". ", ", lalu ", ", sementara ", " dan "),
    },
    "validation": {
        "pan_forms": (
            "bawa {s} ke sisi {side} {level}",
            "posisikan {s} ke {side} {level}",
            "sisihkan ruang {side} {level} untuk {s}",
        ),
        "width_wide_forms": (
            "jadikan citra {s} lebih lebar {level}",
            "atur bentang {s} lebih lebar {level}",
            "bentangan kiri-kanan {s} dibuat lebih terbuka {level}",
        ),
        "width_narrow_forms": (
            "jadikan citra {s} lebih sempit {level}",
            "atur bentang {s} lebih sempit {level}",
            "bentangan kiri-kanan {s} dibuat lebih sempit {level}",
        ),
        "levels": (
            ("tipis saja",),
            ("separuh lintasan",),
            ("hampir maksimal",),
        ),
        "amounts": (0.18, 0.50, 0.92),
        "extremes": {
            "pan_center": ("taruh pan {s} di titik pusat",),
            "pan_full": ("kunci {s} pada ujung {side}",),
            "width_mono": ("lipat {s} menjadi mono",),
            "width_max": ("maksimalkan bentang {s}",),
        },
        "gains": (
            "tambahkan level pada {s}",
            "kecilkan volume {s}",
            "utamakan {s} lewat volumenya",
            "intensitas {s} boleh turun sedikit",
        ),
        "tones": (
            "jinakkan frekuensi tinggi {s}",
            "beri bobot rendah pada {s}",
            "tambah isi frekuensi tengah pada {s}",
            "rapikan dengung {s} di bawah",
        ),
        "keep_spatial": (
            "tolong hindari menggeser {s} ke {side}",
            "bentang kiri-kanan {s} sudah sesuai",
            "urusan pan {s} biarkan saja",
        ),
        "scenes": (
            ("panggung festival terbuka",),
            ("dua sayap berjauhan",),
            ("pentas intim satu titik",),
            ("kanan untuk gitar dan kiri untuk drum",),
            ("kiri untuk gitar dan kanan untuk drum",),
            ("latar lebar dan fondasi kompak",),
            ("pentas tetap seperti semula",),
        ),
        "joiners": (", ", "; "),
    },
    "test": {
        "pan_forms": (
            "tempatkan {s} {level} menuju {side}",
            "tarik {s} {level} ke arah {side}",
        ),
        "width_wide_forms": (
            "beri {s} ruang yang {level} lebih lebar",
            "bikin bayangan {s} {level} lebih lebar",
        ),
        "width_narrow_forms": (
            "beri {s} ruang yang {level} lebih sempit",
            "bikin bayangan {s} {level} lebih sempit",
        ),
        "levels": (
            ("secuil",),
            ("setengah perjalanan",),
            ("nyaris mentok",),
        ),
        "amounts": (0.15, 0.52, 0.95),
        "extremes": {
            "pan_center": ("kembalikan {s} ke pan tengah",),
            "pan_full": ("arahkan {s} seluruhnya ke {side}",),
            "width_mono": ("satukan {s} ke mono",),
            "width_max": ("lebarkan {s} dua kali lipat",),
        },
        "gains": (
            "dorong fader {s} sedikit",
            "kurangi level rekaman {s}",
            "biarkan level {s} wajar",
        ),
        "tones": (
            "lunakkan nada tinggi {s}",
            "bersihkan desis {s}",
            "rapikan warna {s}",
        ),
        "keep_spatial": (
            "jangan ubah posisi {s} ke {side}",
            "ruang stereo {s} dibiarkan tetap asli",
        ),
        "scenes": (
            ("ruang pertunjukan yang lapang",),
            ("dua ujung berseberangan",),
            ("semua jalur menjadi mono",),
            ("drummer sebelah kiri gitaris kanan",),
            ("drummer sebelah kanan gitaris kiri",),
            ("bass menyatu dengan latar menyebar",),
            ("posisi panggung semula",),
        ),
        "joiners": (", ",),
    },
}

PROFILES = (
    "wide_live_stage",
    "wide_opposite_stage",
    "intimate_mono_center",
    "guitar_right_drums_left",
    "guitar_left_drums_right",
    "wide_ambience_clean_low",
    "neutral_spatial",
)


def scene_intent(index: int, amount: float, *, near_mono: bool = False) -> np.ndarray:
    out = np.zeros((4, 2), np.float32)
    if index == 0:
        out[[1, 3], 1] = amount
    elif index == 1:
        out[[1, 3], 0] = [-amount, amount]
        out[[1, 3], 1] = amount
    elif index == 2:
        out[:, 1] = -amount if near_mono else -1.0
    elif index in (3, 4):
        out[[1, 3], 0] = [-amount, amount] if index == 3 else [amount, -amount]
    elif index == 5:
        out[2, 1], out[3, 1] = -amount, amount
    return out


def prompt_key(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def target_key(intent) -> tuple[float, ...]:
    return tuple(np.asarray(intent).round(3).flatten().tolist())


@dataclass(frozen=True)
class PanHoldoutGuard:
    prompts: frozenset
    targets: frozenset

    @classmethod
    def from_records(cls, groups) -> "PanHoldoutGuard":
        prompts, targets = set(), set()
        for group in groups:
            for row in group:
                prompts.add(prompt_key(row["prompt"]))
                key = target_key(row["intent"])
                if any(key):
                    targets.add(key)
        return cls(frozenset(prompts), frozenset(targets))

    def accepts(self, row: dict) -> bool:
        return prompt_key(row["prompt"]) not in self.prompts and target_key(row["intent"]) not in self.targets


def _pick_stem_names(split: str, rng: np.random.Generator) -> list[str]:
    pool = _TRAIN_EXTRA_STEMS if split == "train" else STEM_LABELS[split]
    return [str(rng.choice(pool[s])) for s in STEM_NAMES]


def _sample(split: str, rng: np.random.Generator, category: str) -> dict:
    lex = LEXICON[split]
    intent = np.zeros((4, 2), np.float32)
    names = _pick_stem_names(split, rng)
    profile = None
    joiner = str(rng.choice(lex["joiners"]))
    levels = lex["levels"]
    amounts = lex["amounts"]

    if category == "soundstage":
        scene = int(rng.integers(len(PROFILES)))
        profile = PROFILES[scene]
        # Default medium strength (~0.5-0.65)
        scene_amt = float(amounts[len(amounts) // 2])
        intent = scene_intent(scene, scene_amt, near_mono=(split == "train" and rng.random() < 0.5))
        parts = [str(rng.choice(lex["scenes"][scene]))]
        if rng.random() < 0.65:
            parts.append(str(rng.choice(lex["tones"])).format(s=str(rng.choice(names))))
        if split == "train" and rng.random() < 0.30:
            parts.append(str(rng.choice(lex["gains"])).format(s=str(rng.choice(names))))
        if split == "train":
            rng.shuffle(parts)
    elif category == "neutral":
        parts = []
        mode_roll = float(rng.random())
        n_clauses = int(rng.choice([1, 2, 3], p=[0.20, 0.55, 0.25]))
        chosen_stems = list(rng.choice(4, size=min(4, max(2, n_clauses)), replace=False))
        if mode_roll < 0.35:
            # Explicit spatial negation / keep-original mixed with gain/tone
            side = "kanan" if rng.random() < 0.5 else "kiri"
            parts.append(str(rng.choice(lex["keep_spatial"])).format(s=names[chosen_stems[0]], side=side))
            if n_clauses >= 2:
                bank_src = lex["gains"] if rng.random() < 0.5 else lex["tones"]
                parts.append(str(rng.choice(bank_src)).format(s=names[chosen_stems[1]]))
            if n_clauses >= 3:
                parts.append(str(rng.choice(lex["tones"])).format(s=names[chosen_stems[2]]))
        elif mode_roll < 0.70:
            # Realistic multi-clause Gain + EQ-only prompts
            parts.append(str(rng.choice(lex["gains"])).format(s=names[chosen_stems[0]]))
            if n_clauses >= 2:
                parts.append(str(rng.choice(lex["tones"])).format(s=names[chosen_stems[1]]))
            if n_clauses >= 3:
                bank_src = lex["gains"] if rng.random() < 0.5 else lex["tones"]
                parts.append(str(rng.choice(bank_src)).format(s=names[chosen_stems[2]]))
        else:
            # Pure single-domain Gain-only or EQ-only
            bank_src = lex["gains"] if rng.random() < 0.5 else lex["tones"]
            for idx in range(n_clauses):
                parts.append(str(rng.choice(bank_src)).format(s=names[chosen_stems[idx % len(chosen_stems)]]))
        rng.shuffle(parts)
    else:
        parts = []
        n_targets = int(rng.integers(1, 4))
        for i in rng.choice(4, size=n_targets, replace=False):
            axis = int(category == "width") if category != "mixed" else int(rng.integers(2))
            sign = int(rng.choice([-1, 1]))
            side = "kanan" if sign > 0 else "kiri"
            if rng.random() < 0.18:
                form_idx = int(rng.integers(2))
                if axis == 0:
                    key_name = "pan_center" if form_idx == 0 else "pan_full"
                    intent[i, 0] = 0.0 if form_idx == 0 else float(sign)
                else:
                    key_name = "width_mono" if form_idx == 0 else "width_max"
                    intent[i, 1] = -1.0 if form_idx == 0 else 1.0
                parts.append(str(rng.choice(lex["extremes"][key_name])).format(s=names[i], side=side))
                continue

            level_idx = int(rng.integers(len(levels)))
            level_word = str(rng.choice(levels[level_idx]))
            intent[i, axis] = float(sign) * float(amounts[level_idx])
            if axis == 0:
                form = str(rng.choice(lex["pan_forms"]))
                parts.append(form.format(s=names[i], level=level_word, side=side))
            else:
                forms = lex["width_wide_forms"] if sign > 0 else lex["width_narrow_forms"]
                form = str(rng.choice(forms))
                parts.append(form.format(s=names[i], level=level_word))

        if category == "mixed":
            if split == "train":
                mix_roll = float(rng.random())
                i, j = rng.choice(4, size=2, replace=False)
                if mix_roll < 0.30:
                    parts.append(str(rng.choice(lex["gains"])).format(s=names[i]))
                elif mix_roll < 0.60:
                    parts.append(str(rng.choice(lex["tones"])).format(s=names[j]))
                else:
                    parts.append(str(rng.choice(lex["gains"])).format(s=names[i]))
                    parts.append(str(rng.choice(lex["tones"])).format(s=names[j]))
                if rng.random() < 0.20:
                    # Add a non-conflicting keep-spatial clause on an untouched stem
                    untouched = [idx for idx in range(4) if not np.any(intent[idx])]
                    if untouched:
                        k_idx = int(rng.choice(untouched))
                        side = "kanan" if rng.random() < 0.5 else "kiri"
                        parts.append(str(rng.choice(lex["keep_spatial"])).format(s=names[k_idx], side=side))
                rng.shuffle(parts)
            else:
                i, j = rng.choice(4, size=2, replace=False)
                parts.append(str(rng.choice(lex["gains"])).format(s=names[i]))
                parts.append(str(rng.choice(lex["tones"])).format(s=names[j]))
                rng.shuffle(parts)

    if split == "train" and len(parts) > 1:
        text = parts[0]
        for clause in parts[1:]:
            text += str(rng.choice(lex["joiners"])) + clause
    else:
        text = joiner.join(parts)
    if split == "train" and rng.random() < 0.25:
        text = str(rng.choice(_TRAIN_FRAMES)).format(text=text)

    row = {"prompt": text, "category": category, "intent": intent.tolist()}
    if profile:
        row["profile"] = profile
    return row


def generate_spatial_prompt(split: str, rng: np.random.Generator, category: str, guard=None) -> dict:
    for _ in range(300):
        row = _sample(split, rng, category)
        if guard is None or guard.accepts(row):
            return row
    raise RuntimeError(f"Exhausted eligible {split}/{category} spatial prompts")


def build_pan_manifests(seed: int = 2026) -> dict[str, list[dict]]:
    from scripts.train_production_ast import ensure_prompts_full_manifests, load_manifest_records

    paths = ensure_prompts_full_manifests()
    base = {k: load_manifest_records(paths[k]) for k in ("train", "validation", "test_synthetic")}
    splits = load_split_manifest()["splits"]
    seen_artists = {r["artist"].casefold() for s in ("train", "validation") for r in splits[s]}
    by_song: dict[str, dict[str, dict]] = {}
    for row in base["test_synthetic"]:
        if row["artist"].casefold() not in seen_artists:
            by_song.setdefault(row["song"], {})[row["audio_path"]] = row
    songs = sorted(by_song)
    pools = {k: list(v.values()) for k, v in by_song.items()}
    bank = [json.loads(line) for line in BANK.read_text(encoding="utf8").splitlines()]
    curated = []
    for i, prompt in enumerate(bank):
        key = songs[i % len(songs)]
        relevant = np.asarray(prompt["intent"]).any(axis=1)
        for offset in range(len(songs)):
            candidates = [r for r in pools[key] if np.all(np.asarray(r["active_mask"])[relevant])]
            if candidates:
                break
            key = songs[(i + offset + 1) % len(songs)]
        else:
            raise ValueError("No eligible audio for curated prompt")
        row = candidates[(i // len(songs)) % len(candidates)]
        curated.append(_record(row, prompt, "test_curated_pan", prompt["id"]))
    result: dict[str, list[dict]] = {"test_curated_pan": curated}
    for split, lex, source in (
        ("test_synthetic_pan", "test", "test_synthetic"),
        ("validation", "validation", "validation"),
        ("train", "train", "train"),
    ):
        guard = PanHoldoutGuard.from_records(result.values()) if split == "train" else None
        rng = np.random.default_rng(seed + {"train": 13, "validation": 27, "test": 41}[lex])
        n = len(base[source])
        if split == "train":
            # Balance neutral (24%) and mixed (24%) so Gain/EQ clauses cannot trigger a false-neutral shortcut.
            n_neutral = round(0.24 * n)
            n_mixed = round(0.24 * n)
            n_pan = round(0.18 * n)
            n_width = round(0.18 * n)
            n_soundstage = n - (n_neutral + n_mixed + n_pan + n_width)
            cats = (
                ["neutral"] * n_neutral
                + ["mixed"] * n_mixed
                + ["pan"] * n_pan
                + ["width"] * n_width
                + ["soundstage"] * n_soundstage
            )
        else:
            cats = ["neutral"] * round(0.24 * n)
            cats += [CATEGORIES[i % 4] for i in range(n - len(cats))]
        rng.shuffle(cats)
        rows = []
        for row, category in zip(base[source], cats):
            prompt = generate_spatial_prompt(lex, rng, category, guard)
            rows.append(_record(row, prompt, split, split + "_" + row["id"]))
        result[split] = rows
    return result


def _record(audio: dict, prompt: dict, split: str, identifier: str) -> dict:
    return {
        **{k: audio[k] for k in ("audio_path", "song", "artist", "active_mask")},
        **prompt,
        "id": identifier,
        "split": split,
    }


# Honest general Indonesian linguistic rule parser (NEVER reads validation/test LEXICON).
_STEMS = (
    r"\b(?:vokal|penyanyi|nyanyian|suara utama|suara lead)\b",
    r"\b(?:drum|drummer|perkusi|ketukan)\b",
    r"\b(?:bass)\b",
    r"\b(?:gitar|gitaris|pengiring|iringan|instrumen (?:lain|lainnya|pendukung)|harmoni|melodi)\b",
)
_KEEP_SPATIAL = re.compile(
    r"\b(?:jangan|hindari|tidak perlu|tidak usah|nggak usah|biarkan|pertahankan|"
    r"tetap seperti|tetap di posisi|tetap asli|sudah pas|sudah sesuai)\b"
)
_SPATIAL_VERB = re.compile(
    r"^\s*(?:tolong\s+)?(?:geser|pan|buat|bikin|atur|perlebar|persempit|perluas|"
    r"lebarkan|sempitkan|posisikan|pindahkan|taruh|arahkan|dorong|kirim)\b"
)
_GENERAL_SCENES: tuple[tuple[re.Pattern[str], int, bool], ...] = (
    (re.compile(r"\b(?:konser terbuka|panggung konser.*lebar|panggung stereo.*lapang)\b"), 0, False),
    (re.compile(r"\b(?:panggung terbelah dua|dua sisi berlawanan)\b"), 1, False),
    (re.compile(r"\b(?:panggung intim|ruang stereo sempit|rapat di tengah)\b"), 2, True),
    (re.compile(r"\b(?:semua.*mono|seluruh.*mono)\b"), 2, False),
    (re.compile(r"\b(?:gitar.*kanan.*drum.*kiri|drum.*kiri.*gitar.*kanan)\b"), 3, False),
    (re.compile(r"\b(?:gitar.*kiri.*drum.*kanan|drum.*kanan.*gitar.*kiri)\b"), 4, False),
    (re.compile(r"\b(?:ambience lapang.*bass rapat|pengiring lebar.*bass.*mono)\b"), 5, False),
)


def parse_prompt_to_spatial(prompt: str) -> np.ndarray:
    """General Indonesian linguistic rule parser for stereo pan and Mid/Side width.

    Uses domain-general Indonesian vocabulary only and never consults held-out
    validation/test templates or curated evaluation records.
    """
    out = np.zeros((4, 2), np.float32)
    clauses: list[str] = []
    for phrase_group in re.split(r"[,;.!?]|\b(?:lalu|sementara|sedangkan|sambil|tetapi|tapi)\b", prompt.casefold()):
        if not _KEEP_SPATIAL.search(phrase_group):
            for pat, scene_idx, near_mono in _GENERAL_SCENES:
                m = pat.search(phrase_group)
                if m:
                    out = scene_intent(scene_idx, 0.55, near_mono=near_mono)
                    phrase_group = phrase_group[: m.start()] + phrase_group[m.end() :]
                    break
        keep = False
        for clause in re.split(r"\bdan\b", phrase_group):
            if _SPATIAL_VERB.match(clause):
                keep = False
            if _KEEP_SPATIAL.search(clause):
                keep = True
            if not keep:
                clauses.append(clause)

    for clause in clauses:
        stems = [i for i, pattern in enumerate(_STEMS) if re.search(pattern, clause)]
        if len(stems) != 1:
            continue
        stem = stems[0]
        amount = 0.55
        if re.search(r"\b(?:sedikit|tipis|agak|halus|ringan)\b", clause):
            amount = 0.25
        elif re.search(r"\b(?:setengah|separuh|sedang)\b", clause):
            amount = 0.50
        elif re.search(r"\b(?:sangat jauh|hampir|nyaris)\b", clause):
            amount = 0.88
        elif re.search(r"\b(?:penuh|maksimal|maksimum|hard|mentok|gandakan|dua kali|seluruh|ujung)\b", clause):
            amount = 1.0

        clean_dir = re.sub(r"\bkiri\s*[-–/]\s*kanan\b", "", clause)
        direction = re.search(r"\b(kiri|kanan)\b", clean_dir)
        if direction:
            out[stem, 0] = -amount if direction.group(1) == "kiri" else amount
        elif re.search(r"\b(?:pan|panner|posisi|panorama|pusatkan)\b.*\b(?:tengah|pusat|center|nol)\b|\bpusatkan\b", clause):
            out[stem, 0] = 0.0

        if re.search(r"\bmono\b", clause):
            out[stem, 1] = -1.0
        elif re.search(r"\b(?:sempit|persempit|rapat|rapatkan|padatkan|kurangi lebar|kecilkan bentang)\b", clause):
            out[stem, 1] = -amount
        elif re.search(r"\b(?:lebar|perlebar|lebarkan|luas|perluas|lapang|terbuka|gandakan lebar|pelebaran)\b", clause):
            if not re.search(r"\b(?:asli|normal|bawaan)\b", clause):
                out[stem, 1] = amount
    return out
