"""Café additions to the full Run 020 training manifest."""
from collections import Counter
from pathlib import Path

import numpy as np

from online_lvc.metrics import tokenize_caption
from scratch_caption.common import file_hash, read_json

CAFE_DATASET = "cafe_public_teacher_020"
BREAKFAST_DATASET = "breakfast_actions_020"
EPIC_DATASET = "epic_kitchens100_020"
# Counts from the completed Run 020's dataset_summary.json.
MINIMUM_RECORDS = {
    "activitynet_open": 7249,
    "msrvtt_open": 7010,
    "uca_cctv_sentences": 4454,
    "charades_sta_expanded": 3367,
    "hmdb51_sentences": 2295,
    "meva_open_surveillance": 49,
}
MINIMUM_TIMELINES = {
    "charades_sta_timelines": 300,
    "uca_cctv_timelines": 500,
    "activitynet_timelines": 550,
}


def require_original_run020(manifest):
    clips = Counter(row["dataset"] for row in manifest["records"] if row["split"] == "train")
    timelines = Counter(row["dataset"] for row in manifest["timelines"] if row["split"] == "train")
    missing = {name: (observed[name], count)
               for observed, minimum in ((clips, MINIMUM_RECORDS), (timelines, MINIMUM_TIMELINES))
               for name, count in minimum.items() if observed[name] < count}
    if sum(clips.values()) < 27415 or sum(timelines.values()) < 1350 or missing:
        raise ValueError(f"Run 020 corpus incomplete: {sum(clips.values())} clips, "
                         f"{sum(timelines.values())} timelines; observed/required {missing}")


def load_cafe_overlay(folder: Path, vocab_spec: dict):
    overlay = read_json(folder / "cafe_train_manifest.json")
    rows = overlay["records"]
    sources = overlay["sources"]
    if set(sources) != set("ABCD") or len({v["sha256"] for v in sources.values()}) != 4:
        raise ValueError("Café training must use the four independent public sources A–D")
    supplemental = overlay.get("supplemental_sources", {})
    if supplemental and set(supplemental) != {BREAKFAST_DATASET, EPIC_DATASET}:
        raise ValueError("Expanded training requires both Breakfast and EPIC-KITCHENS RGB")
    ids = set()
    for row in rows:
        dataset = row["dataset"]
        if dataset == CAFE_DATASET:
            allowed = row["place"] in sources
        else:
            allowed = dataset in supplemental and bool(row["sentences"])
            if dataset == BREAKFAST_DATASET:
                allowed = allowed and int(row["participant"][1:]) % 5 != 0
        if row["split"] != "train" or not allowed or row["case_id"] in ids:
            raise ValueError(f"Invalid Café training row: {row['case_id']}")
        media = folder / row["cache"]
        if not media.resolve().is_relative_to(folder.resolve()) or file_hash(media) != row["cache_sha256"]:
            raise ValueError(f"Invalid Café cache: {row['cache']}")
        row["cache"] = str(media.resolve())
        ids.add(row["case_id"])
    if {row["place"] for row in rows if row["dataset"] == CAFE_DATASET} != set(sources):
        raise ValueError("Empty or incomplete Café overlay")
    for name, metadata in supplemental.items():
        subset = [row for row in rows if row["dataset"] == name]
        if len(subset) != metadata["counts"]["clips"] or len({row["video_id"] for row in subset}) < 2:
            raise ValueError(f"Supplemental dataset incomplete: {name}")
    words = vocab_spec["words"]
    counts = Counter(w for row in rows for sentence in row["sentences"] for w in tokenize_caption(sentence))
    added_words = sorted(w for w in counts.keys() - set(words) if counts[w] >= vocab_spec.get("min_freq", 2))
    extended = words + added_words
    return rows, dict(vocab_spec, words=extended, size=len(extended)), dict(
        records=len(rows), sources=sources, supplemental_sources=supplemental,
        counts_by_dataset=dict(Counter(row["dataset"] for row in rows)), added_words=added_words,
        manifest_sha256=file_hash(folder / "cafe_train_manifest.json"),
    )


def mix_cafe_into_batches(batches, records, first_cafe, seed):
    """Replace real examples of the same activity type throughout the original epoch."""
    rng = np.random.default_rng(seed)
    mixed = [(list(indices), list(flags)) for indices, flags in batches]
    slots = {False: [], True: []}
    for batch, (indices, flags) in enumerate(mixed):
        for offset, (index, synthetic) in enumerate(zip(indices, flags)):
            if not synthetic:
                slots[bool(records[index]["sentences"])].append((batch, offset))
    for available in slots.values():
        rng.shuffle(available)
    for index in range(first_cafe, len(records)):
        available = slots[bool(records[index]["sentences"])]
        if not available:
            raise ValueError("Original batch budget cannot place every Café sample")
        batch, offset = available.pop()
        mixed[batch][0][offset] = index
    return mixed


def mix_supplemental_balanced(
    batches,
    records,
    first_supp: int,
    seed: int,
    max_fixed_ratio: float = 0.14,
    fixed_debias_power: float = 0.70,
    must_include: set[int] | None = None,
):
    """Mix Café overlay + fixed-camera clips without oversampling short fixed-camera templates.

    - Keeps every real Café / supplemental overlay clip (active & silence).
    - Caps fixed-camera (`dataset == "fixed_camera"`) placements to `max_fixed_ratio` of active slots
      and samples them with inverse caption-frequency weighting `1 / count(caption)^p` so frequent
      short templates ("a person picks up a pin", "a person moves an item") cannot dominate the epoch.
    - Guarantees every index in `must_include` (e.g. reviewed hard-pair endpoints) is placed.
    """
    rng = np.random.default_rng(seed)
    mixed = [(list(indices), list(flags)) for indices, flags in batches]
    slots = {False: [], True: []}
    for batch, (indices, flags) in enumerate(mixed):
        for offset, (index, synthetic) in enumerate(zip(indices, flags)):
            if not synthetic:
                slots[bool(records[index]["sentences"])].append((batch, offset))
    for available in slots.values():
        rng.shuffle(available)

    required = set(must_include or ())
    cafe_indices: list[int] = []
    fixed_active: list[int] = []
    fixed_silence: list[int] = []
    for index in range(first_supp, len(records)):
        rec = records[index]
        if rec.get("dataset") == "fixed_camera":
            if rec.get("sentences"):
                fixed_active.append(index)
            else:
                fixed_silence.append(index)
        else:
            cafe_indices.append(index)

    selected: list[int] = list(cafe_indices) + list(fixed_silence)
    if fixed_active:
        n_act_slots = len(slots[True])
        budget = len(fixed_active) if max_fixed_ratio <= 0.0 else min(
            len(fixed_active), max(len(required), round(n_act_slots * max_fixed_ratio))
        )
        mandatory = [i for i in fixed_active if i in required]
        optional = [i for i in fixed_active if i not in required]
        rem = max(0, budget - len(mandatory))
        picked_fixed = list(mandatory)
        if rem > 0 and optional:
            if rem >= len(optional):
                picked_fixed.extend(optional)
            else:
                cap_cnt: Counter = Counter()
                keys: list[str] = []
                for idx in optional:
                    s0 = (records[idx].get("sentences") or [""])[0].strip().lower()
                    keys.append(s0)
                    cap_cnt[s0] += 1
                weights = np.array(
                    [1.0 / (float(cap_cnt[k]) ** fixed_debias_power) for k in keys],
                    dtype=np.float64,
                )
                weights /= weights.sum()
                chosen = rng.choice(len(optional), size=rem, replace=False, p=weights)
                picked_fixed.extend(optional[int(j)] for j in chosen)
        selected.extend(picked_fixed)

    for index in selected:
        available = slots[bool(records[index]["sentences"])]
        if not available:
            raise ValueError("Original batch budget cannot place every supplemental sample")
        batch, offset = available.pop()
        mixed[batch][0][offset] = index
    return mixed
