"""Versioned Indonesian spatial prompt splits, labelled in vocals/drums/bass/other order."""
import json
import re
from dataclasses import dataclass

import numpy as np

from wadidaw.data.musdb import ROOT, load_split_manifest
from wadidaw.data.prompts import STEM_LABELS, STEM_NAMES

CATEGORIES = ("pan", "width", "soundstage", "mixed", "neutral")
BANK = ROOT / "data/prompts/test_curated_pan.jsonl"
# Each split has separate clause constructions, intensity phrases and scene descriptions.
LEXICON = {
    "train": (
        ("geser {s} {level} ke {side}", "pan {s} {level} ke {side}"),
        ("buat stereo {s} {level} lebih {width}", "atur lebar {s} {level} lebih {width}"),
        ("sedikit", "cukup jauh", "sangat jauh"), (.25, .6, .9),
        ("naikkan volume {s}", "turunkan gain {s} sedikit", "angkat level {s}"),
        ("hangatkan warna {s}", "potong treble {s}", "tingkatkan midrange {s}"),
        ("seperti konser terbuka", "panggung terbelah dua", "panggung intim dengan ruang stereo sempit",
         "gitar kanan dengan drum di kiri", "gitar kiri dengan drum di kanan",
         "ambience lapang dengan bass rapat", "tata panggung asli")),
    "validation": (
        ("bawa {s} ke sisi {side} {level}", "posisikan {s} ke {side} {level}"),
        ("jadikan citra {s} lebih {width} {level}", "atur bentang {s} lebih {width} {level}"),
        ("tipis saja", "separuh lintasan", "hampir maksimal"), (.18, .5, .92),
        ("tambahkan level pada {s}", "kecilkan volume {s}"),
        ("jinakkan frekuensi tinggi {s}", "beri bobot rendah pada {s}"),
        ("panggung festival terbuka", "dua sayap berjauhan", "pentas intim satu titik",
         "kanan untuk gitar dan kiri untuk drum", "kiri untuk gitar dan kanan untuk drum",
         "latar lebar dan fondasi kompak", "pentas tetap seperti semula")),
    "test": (
        ("tempatkan {s} {level} menuju {side}", "tarik {s} {level} ke arah {side}"),
        ("beri {s} ruang yang {level} lebih {width}", "bikin bayangan {s} {level} lebih {width}"),
        ("secuil", "setengah perjalanan", "nyaris mentok"), (.15, .52, .95),
        ("dorong fader {s} sedikit", "kurangi level rekaman {s}"),
        ("lunakkan nada tinggi {s}", "bersihkan desis {s}"),
        ("ruang pertunjukan yang lapang", "dua ujung berseberangan", "semua jalur menjadi mono",
         "drummer sebelah kiri gitaris kanan", "drummer sebelah kanan gitaris kiri",
         "bass menyatu dengan latar menyebar", "posisi panggung semula")),
}
PROFILES = ("wide_live_stage", "wide_opposite_stage", "intimate_mono_center",
            "guitar_right_drums_left", "guitar_left_drums_right", "wide_ambience_clean_low",
            "neutral_spatial")


def scene_intent(index, amount, *, near_mono=False):
    out = np.zeros((4, 2), np.float32)
    if index == 0:
        out[[1, 3], 1] = amount
    elif index == 1:
        out[[1, 3], 0] = [-amount, amount]
        out[[1, 3], 1] = amount
    elif index == 2:
        out[:, 1] = -amount if near_mono else -1
    elif index in (3, 4):
        out[[1, 3], 0] = [-amount, amount] if index == 3 else [amount, -amount]
    elif index == 5:
        out[2, 1], out[3, 1] = -amount, amount
    return out


def prompt_key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def target_key(intent):
    return tuple(np.asarray(intent).round(3).flatten().tolist())


@dataclass(frozen=True)
class PanHoldoutGuard:
    prompts: frozenset
    targets: frozenset

    @classmethod
    def from_records(cls, groups):
        prompts, targets = set(), set()
        for group in groups:
            for row in group:
                prompts.add(prompt_key(row["prompt"]))
                key = target_key(row["intent"])
                if any(key):
                    targets.add(key)
        return cls(frozenset(prompts), frozenset(targets))

    def accepts(self, row):
        return prompt_key(row["prompt"]) not in self.prompts and target_key(row["intent"]) not in self.targets


def _sample(split, rng, category):
    pan_forms, width_forms, levels, amounts, gains, tones, scenes = LEXICON[split]
    intent = np.zeros((4, 2), np.float32)
    names = [rng.choice(STEM_LABELS[split][s]) for s in STEM_NAMES]
    profile = None
    if category == "soundstage":
        scene = int(rng.integers(len(PROFILES)))
        profile = PROFILES[scene]
        # Add a meaningful secondary instruction without changing the integrity of the scene.
        intent = scene_intent(scene, amounts[1], near_mono=(split == "train"))
        parts = [scenes[scene]]
        if rng.random() < .6:
            parts.append(rng.choice(tones).format(s=rng.choice(names)))
    else:
        parts = []
        if category != "neutral":
            for i in rng.choice(4, size=int(rng.integers(1, 4)), replace=False):
                axis = int(category == "width") if category != "mixed" else int(rng.integers(2))
                sign = int(rng.choice([-1, 1]))
                level = int(rng.integers(len(levels)))
                if rng.random() < .16:
                    variants = {
                        "train": ("pusatkan pan {s}", "pan {s} penuh ke {side}", "jadikan {s} mono", "gandakan lebar {s}"),
                        "validation": ("taruh pan {s} di titik pusat", "kunci {s} pada ujung {side}", "lipat {s} menjadi mono", "maksimalkan bentang {s}"),
                        "test": ("kembalikan {s} ke pan tengah", "arahkan {s} seluruhnya ke {side}", "satukan {s} ke mono", "lebarkan {s} dua kali lipat"),
                    }
                    form_idx = int(rng.integers(2))
                    intent[i, axis] = (0., sign)[form_idx] if axis == 0 else (-1., 1.)[form_idx]
                    parts.append(variants[split][axis * 2 + form_idx].format(s=names[i], side="kanan" if sign > 0 else "kiri"))
                    continue
                intent[i, axis] = sign * amounts[level]
                form = rng.choice((pan_forms, width_forms)[axis])
                parts.append(form.format(s=names[i], level=levels[level], side=("kanan" if sign > 0 else "kiri"),
                                         width=("lebar" if sign > 0 else "sempit")))
        if category in ("neutral", "mixed"):
            i, j = rng.choice(4, size=2, replace=False)
            parts += [rng.choice(gains).format(s=names[i]), rng.choice(tones).format(s=names[j])]
            rng.shuffle(parts)
    row = {"prompt": ", ".join(parts), "category": category, "intent": intent.tolist()}
    if profile:
        row["profile"] = profile
    return row


def generate_spatial_prompt(split, rng, category, guard=None):
    for _ in range(200):
        row = _sample(split, rng, category)
        if guard is None or guard.accepts(row):
            return row
    raise RuntimeError(f"Exhausted eligible {split}/{category} spatial prompts")


def build_pan_manifests(seed=2026):
    from scripts.train_production_ast import ensure_prompts_full_manifests, load_manifest_records

    paths = ensure_prompts_full_manifests()
    base = {k: load_manifest_records(paths[k]) for k in ("train", "validation", "test_synthetic")}
    splits = load_split_manifest()["splits"]
    seen_artists = {r["artist"].casefold() for s in ("train", "validation") for r in splits[s]}
    by_song = {}
    for row in base["test_synthetic"]:
        if row["artist"].casefold() not in seen_artists:
            by_song.setdefault(row["song"], {})[row["audio_path"]] = row
    songs = sorted(by_song)
    pools = {k: list(v.values()) for k,v in by_song.items()}
    bank = [json.loads(line) for line in BANK.read_text(encoding="utf8").splitlines()]
    curated = []
    for i, prompt in enumerate(bank):
        # Rotate songs separately for each category to cover the complete held-out artist subset.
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
    result = {"test_curated_pan": curated}
    for split, lex, source in (("test_synthetic_pan", "test", "test_synthetic"),
                               ("validation", "validation", "validation"), ("train", "train", "train")):
        guard = PanHoldoutGuard.from_records(result.values()) if split == "train" else None
        rng = np.random.default_rng(seed + {"train": 13, "validation": 27, "test": 41}[lex])
        n = len(base[source])
        # Exact 24% neutral, with the remainder spread across the four spatial categories.
        cats = ["neutral"] * round(.24 * n)
        cats += [CATEGORIES[i % 4] for i in range(n - len(cats))]
        rng.shuffle(cats)
        rows = []
        for row, category in zip(base[source], cats):
            prompt = generate_spatial_prompt(lex, rng, category, guard)
            rows.append(_record(row, prompt, split, split + "_" + row["id"]))
        result[split] = rows
    return result


def _record(audio, prompt, split, identifier):
    return {**{k: audio[k] for k in ("audio_path", "song", "artist", "active_mask")},
            **prompt, "id": identifier, "split": split}


# Rules describe language and never consult labelled evaluation records.
_STEMS = (r"vokal|penyanyi|nyanyian|suara utama", r"drum|drummer|perkusi|ketukan",
          r"bass", r"gitar|pengiring|iringan|instrumen (?:lain|pendukung)|harmoni|melodi")
_KEEP_SPATIAL = re.compile(
    r"\b(?:jangan|hindari|tidak perlu|nggak usah|biarkan|pertahankan|tetap seperti|tetap di posisi|sudah pas|sudah sesuai)\b"
)
_SPATIAL_VERB = re.compile(r"^\s*(?:tolong\s+)?(?:geser|pan|buat|bikin|atur|lebarkan|sempitkan|posisikan|taruh)\b")


def parse_prompt_to_spatial(prompt):
    out = np.zeros((4, 2), np.float32)
    clauses = []
    for phrase_group in re.split(r"[,;.!?]|\b(?:lalu|sementara|sedangkan|sambil|tetapi|tapi)\b", prompt.casefold()):
        if not _KEEP_SPATIAL.search(phrase_group):
            for _, _, _, _, _, _, scenes in LEXICON.values():
                for i, phrase in enumerate(scenes):
                    if phrase in phrase_group:
                        out = scene_intent(i, .6, near_mono="ruang stereo sempit" in phrase)
                        phrase_group = phrase_group.replace(phrase, "")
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
        amount = .6
        if re.search(r"sedikit|tipis|secuil|agak|seujung|dekat pusat", clause):
            amount = .25
        elif re.search(r"setengah|separuh|lima puluh persen", clause):
            amount = .5
        elif re.search(r"sangat jauh|nyaris|hampir", clause):
            amount = .9
        elif re.search(r"ujung|penuh|maksimum|dua kali|habis|seluruh|semua", clause):
            amount = 1.
        direction = re.search(r"\b(kiri|kanan)\b", re.sub(r"\bkiri\s*[-–/]\s*kanan\b", "", clause))
        if direction:
            out[stem, 0] = -amount if direction[1] == "kiri" else amount
        elif re.search(r"\b(?:pan|panner|posisi|panorama)\b.*\b(?:tengah|pusat|nol)\b", clause):
            out[stem, 0] = 0.
        if "mono" in clause or "identik" in clause:
            out[stem, 1] = -1
        elif re.search(r"sempit|rapatkan|kurangi bentang|sisakan separuh lebar", clause):
            out[stem, 1] = -amount
        elif re.search(r"lebar|lapang|menyebar|bentangkan|buka stereo", clause):
            out[stem, 1] = 0. if re.search(r"asli|normal|bawaan", clause) else amount
    return out
