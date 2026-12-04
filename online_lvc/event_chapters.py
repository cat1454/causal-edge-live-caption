"""Dynamic Online Event Boundary Detection & Flexible (~15s) Chapter Popup Summarizer (PBL6 - DUT IT).

Turns a continuous stream of short causal micro-captions (every ~1.5s) into flexible,
variable-length event chapters (`min_sec <= dur <= max_sec`, centered around `target_sec ~ 15s`):
  - Emits an instant **Scene Start Popup** when a new active scene begins.
  - Closes **early (< 15s)** when activity stops (sustained silence) or a sharp crowd/semantic
    scene transition occurs after `min_sec`.
  - Extends **flexibly (> 15s up to max_sec)** while the same ongoing activity remains coherent,
    closing cleanly at the first natural pause/shift or hard cap.
  - Consolidates all micro-captions, actions, and tracked people inside the chapter via
    weighted consensus (arXiv:2406.14206v2-inspired outlier-resistant summarization) into a
    concise Vietnamese + English Chapter Title and Popup Summary Card.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .metrics import tokenize_caption

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "of",
        "and", "with", "from", "into", "out", "it", "there", "this", "that", "they",
        "he", "she", "his", "her", "their", "by", "for", "up", "down", "around",
    }
)

# Outlier crime-domain tokens from UCF-Crime that should require repeated consensus (>= 45% steps)
# before surfacing into general café/civilian chapter titles
_HIGH_BAR_TOKENS = frozenset({"gun", "shoot", "shot", "robbery", "robbed", "knife", "explosion", "exploded", "gangster"})

_ACTION_VI = {
    "walking": "di chuyển / đi lại",
    "sitting": "ngồi nghỉ / đứng tại chỗ",
    "drinking": "uống nước / cầm ly",
    "eating": "ăn uống",
    "opening": "mở cửa / lấy đồ",
    "closing": "đóng cửa / cất đồ",
    "silence": "đứng yên / thao tác nhẹ",
}

_PLACE_VI = [
    (("cashier",), "tại quầy thu ngân"),
    (("counter",), "tại quầy pha chế / thu ngân"),
    (("table", "desk", "chair"), "tại khu vực bàn khách"),
    (("door", "doorway", "entrance"), "tại khu vực cửa ra vào"),
    (("road", "street", "car", "motorcycle"), "khu vực ngoài đường / bãi xe"),
]


def _content_tokens(text: str) -> set[str]:
    return {w for w in tokenize_caption(text) if w not in _STOPWORDS and len(w) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


def format_mmss(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


@dataclass
class ChapterConfig:
    min_sec: float = 6.0
    target_sec: float = 15.0
    max_sec: float = 28.0
    silence_close_sec: float = 4.2
    shift_sim_thresh: float = 0.24
    soft_sim_thresh: float = 0.42
    step_sec: float = 1.5


@dataclass
class _OpenChapter:
    chapter_id: int
    start_sec: float
    is_quiet_chapter: bool
    steps: list[dict[str, Any]] = field(default_factory=list)
    silence_streak_sec: float = 0.0
    shift_streak: int = 0
    best_frame_idx: int = 0
    best_frame_score: float = -1.0


def summarize_chapter_steps(
    chapter_id: int,
    start_sec: float,
    end_sec: float,
    steps: list[dict[str, Any]],
    close_reason: str,
    is_quiet_chapter: bool = False,
) -> dict[str, Any]:
    """Build outlier-resistant consensus Vietnamese + English Chapter Title from buffered steps."""
    dur = max(0.5, round(end_sec - start_sec, 1))
    peoples = [int(s.get("people", 0)) for s in steps]
    max_p = max(peoples) if peoples else 0
    min_p = min(peoples) if peoples else 0
    avg_p = sum(peoples) / max(1, len(peoples))

    # Gather all captions (global + active clusters) and filter high-bar single-step outliers
    raw_caps = [str(s.get("global_sentence", "")).strip() for s in steps if str(s.get("global_sentence", "")).strip() and str(s.get("global_sentence", "")).lower() != "silence"]
    tok_doc_freq: Counter = Counter()
    for c in raw_caps:
        for tok in _content_tokens(c):
            tok_doc_freq[tok] += 1

    n_caps = max(1, len(raw_caps))
    # Reject captions containing high-bar crime words unless supported by >= 45% of steps
    clean_caps = []
    for c in raw_caps:
        ctoks = _content_tokens(c)
        suspicious = [w for w in ctoks if w in _HIGH_BAR_TOKENS and (tok_doc_freq[w] / n_caps) < 0.45]
        if not suspicious:
            clean_caps.append(c)
    pool_caps = clean_caps if clean_caps else raw_caps

    # Pick consensus English sentence (highest average Jaccard similarity + frequency weight)
    consensus_en = "quiet scene with no notable foreground activity"
    if pool_caps and not (is_quiet_chapter and max_p == 0):
        cap_counts = Counter(pool_caps)
        best_c, best_sc = pool_caps[0], -1.0
        tok_sets = {c: _content_tokens(c) for c in cap_counts}
        for c, freq in cap_counts.items():
            mean_sim = sum(_jaccard(tok_sets[c], tok_sets[o]) * f for o, f in cap_counts.items()) / float(len(pool_caps))
            len_bonus = min(1.0, len(c.split()) / 10.0) * 0.12
            sc = mean_sim + 0.15 * (freq / float(len(pool_caps))) + len_bonus
            if sc > best_sc:
                best_sc = sc
                best_c = c
        consensus_en = best_c

    # Dominant actions across both global 017 and cluster 017 tags
    act_counts: Counter = Counter()
    has_interaction = False
    for s in steps:
        ga = str(s.get("global_action", "")).lower()
        if ga and ga != "silence":
            act_counts[ga] += 1
        for cd in s.get("cluster_details", []):
            if cd.get("int"):
                has_interaction = True
            ca = str(cd.get("act", "")).lower()
            if ca and ca != "silence":
                act_counts[ca] += 1

    # Detect place & activity cues from consensus tokens
    all_tok_freq: Counter = Counter()
    for c in pool_caps:
        all_tok_freq.update(_content_tokens(c))
    top_toks = {w for w, cnt in all_tok_freq.items() if cnt >= max(1, int(round(0.25 * len(pool_caps))))}

    place_vi = ""
    for keys, p_vi in _PLACE_VI:
        if any(k in top_toks for k in keys):
            place_vi = p_vi
            break

    # Build concise, natural Vietnamese Chapter Title
    if is_quiet_chapter or (max_p == 0 and not act_counts):
        title_vi = f"Không gian yên tĩnh {place_vi or 'trong quán'} (vắng người, không có hành động)".replace("  ", " ")
        consensus_en = "quiet background scene with no active people"
        severity = "quiet"
    else:
        if max_p >= 6:
            crowd_vi = f"Đông người ({min_p}–{max_p} người)" if min_p != max_p else f"Đông người ({max_p} người)"
        elif max_p >= 2:
            crowd_vi = f"Nhóm {min_p}–{max_p} người" if min_p != max_p else f"Nhóm {max_p} người"
        elif max_p == 1:
            crowd_vi = "1 người"
        else:
            crowd_vi = "Chuyển động trong khung hình"

        # Determine semantic verbs from consensus tokens + 017 actions
        verb_phrases: list[str] = []
        if "talking" in top_toks or has_interaction:
            verb_phrases.append("trao đổi / tương tác")
        if "walking" in act_counts or "walked" in top_toks or "walking" in top_toks:
            verb_phrases.append("di chuyển")
        if "sitting" in act_counts or "sitting" in top_toks:
            verb_phrases.append("ngồi / dừng tại chỗ")
        if "looking" in top_toks or "looked" in top_toks:
            verb_phrases.append("quan sát")
        if "opening" in act_counts or "closing" in act_counts or "money" in top_toks or "cashier" in top_toks:
            verb_phrases.append("thao tác / giao dịch")
        if "drinking" in act_counts or "eating" in act_counts:
            verb_phrases.append("ăn uống")
        if not verb_phrases:
            top_a = act_counts.most_common(1)[0][0] if act_counts else "silence"
            verb_phrases.append(_ACTION_VI.get(top_a, "hoạt động"))

        verb_str = ", ".join(verb_phrases[:2])
        loc_part = f" {place_vi}" if place_vi else ""
        title_vi = f"{crowd_vi}{loc_part}: {verb_str}"
        severity = "crowd" if max_p >= 5 else "active"

    top_actions = [a for a, _ in act_counts.most_common(3)]
    return {
        "chapter_id": chapter_id,
        "start_sec": round(start_sec, 1),
        "end_sec": round(end_sec, 1),
        "duration_sec": dur,
        "time_range": f"{format_mmss(start_sec)}–{format_mmss(end_sec)}",
        "title_vi": title_vi,
        "summary_en": consensus_en,
        "people_min": min_p,
        "people_max": max_p,
        "people_avg": round(avg_p, 1),
        "dominant_actions": top_actions,
        "has_interaction": has_interaction,
        "is_quiet": severity == "quiet",
        "severity": severity,
        "close_reason": close_reason,
        "num_steps": len(steps),
    }


class OnlineEventChapterizer:
    """Strictly causal variable-length (~15s flexible) event chapterizer & popup emitter."""

    def __init__(self, cfg: ChapterConfig | None = None):
        self.cfg = cfg or ChapterConfig()
        self.next_id = 1
        self.current: _OpenChapter | None = None
        self.completed: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.next_id = 1
        self.current = None
        self.completed.clear()

    def _is_step_quiet(self, obs: dict[str, Any]) -> bool:
        ppl = int(obs.get("people", 0))
        g_sil = str(obs.get("global_sentence", "")).strip().lower() == "silence"
        act_sil = str(obs.get("global_action", "")).strip().lower() == "silence"
        return (ppl == 0 and act_sil) or (ppl == 0 and g_sil)

    def _chapter_vocab(self, ch: _OpenChapter) -> set[str]:
        cnt: Counter = Counter()
        for s in ch.steps:
            cnt.update(_content_tokens(str(s.get("global_sentence", ""))))
        # Keep recurring chapter keywords
        min_c = 1 if len(ch.steps) <= 2 else 2
        return {w for w, c in cnt.items() if c >= min_c} or set(cnt.keys())

    def _finalize_current(self, end_sec: float, reason: str) -> dict[str, Any]:
        assert self.current is not None
        ch = self.current
        summary = summarize_chapter_steps(
            chapter_id=ch.chapter_id,
            start_sec=ch.start_sec,
            end_sec=end_sec,
            steps=ch.steps,
            close_reason=reason,
            is_quiet_chapter=ch.is_quiet_chapter,
        )
        summary["best_step_offset"] = ch.best_frame_idx
        self.completed.append(summary)
        self.current = None
        return summary

    def _start_new(self, obs: dict[str, Any], is_quiet: bool) -> dict[str, Any]:
        t_sec = float(obs["t_sec"])
        ch = _OpenChapter(
            chapter_id=self.next_id,
            start_sec=max(0.0, t_sec - self.cfg.step_sec),
            is_quiet_chapter=is_quiet,
            steps=[obs],
        )
        self.next_id += 1
        self.current = ch
        ppl = int(obs.get("people", 0))
        popup = {
            "event_type": "scene_start",
            "chapter_id": ch.chapter_id,
            "t_sec": round(t_sec, 1),
            "is_quiet": is_quiet,
            "headline_vi": (
                f"Cảnh #{ch.chapter_id}: Phát hiện nền yên tĩnh"
                if is_quiet
                else f"Cảnh mới #{ch.chapter_id}: Phát hiện {ppl} người hoạt động"
            ),
            "preview_en": str(obs.get("global_sentence", "")),
        }
        return popup

    def push(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Process one online causal streaming step and return popup/chapter state."""
        t_sec = float(obs["t_sec"])
        is_quiet = self._is_step_quiet(obs)
        closed_chapter: dict[str, Any] | None = None
        scene_popup: dict[str, Any] | None = None

        if self.current is None:
            scene_popup = self._start_new(obs, is_quiet=is_quiet)
        else:
            ch = self.current
            elapsed = max(0.0, t_sec - ch.start_sec)
            prev_t = float(ch.steps[-1]["t_sec"])
            dt = max(0.5, min(4.0, t_sec - prev_t))

            # Track sudden state / semantic / crowd changes causally
            avg_ppl = sum(int(s.get("people", 0)) for s in ch.steps) / float(len(ch.steps))
            cur_ppl = int(obs.get("people", 0))
            ppl_delta = abs(cur_ppl - avg_ppl)
            major_crowd_shift = ppl_delta >= max(2.2, 0.50 * max(1.0, avg_ppl))

            ch_voc = self._chapter_vocab(ch)
            cur_voc = _content_tokens(str(obs.get("global_sentence", "")))
            sem_sim = _jaccard(ch_voc, cur_voc)

            # Check if we should close the open chapter NOW
            should_close = False
            close_reason = ""

            if ch.is_quiet_chapter and not is_quiet:
                # Quiet scene ended immediately because people appeared!
                should_close = True
                close_reason = "Phát hiện người mới xuất hiện"
            elif not ch.is_quiet_chapter:
                if is_quiet:
                    ch.silence_streak_sec += dt
                else:
                    ch.silence_streak_sec = 0.0

                if elapsed >= self.cfg.min_sec and ch.silence_streak_sec >= self.cfg.silence_close_sec:
                    should_close = True
                    close_reason = f"Kết thúc sớm ({elapsed:.0f}s) — hết chuyển động"
                elif elapsed >= self.cfg.max_sec:
                    should_close = True
                    close_reason = f"Đạt ngưỡng tối đa ({elapsed:.0f}s) — cắt đoạn mới"
                elif elapsed >= self.cfg.target_sec:
                    # Flexible soft-close zone [target_sec .. max_sec]:
                    # Keep extending if same coherent event continues; close on any gentle shift!
                    if major_crowd_shift or sem_sim < self.cfg.soft_sim_thresh or is_quiet:
                        should_close = True
                        close_reason = (
                            f"Tóm tắt linh động ({elapsed:.0f}s) — chuyển nhịp hành động"
                            if elapsed > self.cfg.target_sec + 1.5
                            else f"Đủ khung chuẩn ~{self.cfg.target_sec:.0f}s"
                        )
                elif elapsed >= self.cfg.min_sec:
                    # Early-close zone [min_sec .. target_sec]: require sustained sharp shift (2 steps)
                    if major_crowd_shift or sem_sim < self.cfg.shift_sim_thresh:
                        ch.shift_streak += 1
                    else:
                        ch.shift_streak = 0
                    if ch.shift_streak >= 2:
                        should_close = True
                        close_reason = f"Chuyển cảnh sớm ({elapsed:.0f}s) — thay đổi người/hành động"
            else:
                # Quiet chapter reached target_sec
                if elapsed >= self.cfg.target_sec:
                    should_close = True
                    close_reason = f"Đoạn nền tĩnh ({elapsed:.0f}s)"

            if should_close:
                closed_chapter = self._finalize_current(end_sec=prev_t, reason=close_reason)
                scene_popup = self._start_new(obs, is_quiet=is_quiet)
            else:
                ch.steps.append(obs)
                sc_f = cur_ppl * 5.0 + (0.0 if is_quiet else 4.0)
                if sc_f > ch.best_frame_score:
                    ch.best_frame_score = sc_f
                    ch.best_frame_idx = len(ch.steps) - 1

        assert self.current is not None
        active_info = {
            "chapter_id": self.current.chapter_id,
            "start_sec": round(self.current.start_sec, 1),
            "elapsed_sec": round(max(0.0, t_sec - self.current.start_sec), 1),
            "target_sec": self.cfg.target_sec,
            "max_sec": self.cfg.max_sec,
            "is_quiet": self.current.is_quiet_chapter,
        }
        return {
            "scene_popup": scene_popup,
            "closed_chapter": closed_chapter,
            "active_chapter": active_info,
        }

    def flush(self) -> dict[str, Any] | None:
        """Close and summarize any remaining open chapter at end-of-video."""
        if self.current is None or not self.current.steps:
            return None
        end_t = float(self.current.steps[-1]["t_sec"])
        dur = max(0.5, end_t - self.current.start_sec)
        return self._finalize_current(end_sec=end_t, reason=f"Kết thúc luồng video ({dur:.0f}s)")
