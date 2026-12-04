"""CPU unit tests for Stage 3: CausalByteTracker, C2EvidenceCaptionDecoder, and 0-hallucination faithfulness auditor."""

from __future__ import annotations

import numpy as np
import torch

from online_lvc_pt.c2_event_captioner import (
    C2Config,
    C2EvidenceCaptionDecoder,
    C2WordTokenizer,
    audit_caption_faithfulness,
    encode_event_row_slots,
    render_event_caption_template,
    summarize_interval_from_event_table,
)
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.r4_state_model import EventTableRow
from scripts.train_pt_c2_captioner import verify_c2_strict_causality


def test_causal_byte_tracker_continuity_and_occlusion_recovery():
    trk = CausalByteTracker(high_thresh=0.5, low_thresh=0.2, iou_high=0.25, iou_low=0.15, max_missed=4)
    # Frame 0: high-conf person at [100, 100, 180, 300]
    a0 = trk.update(np.array([[100, 100, 180, 300]], dtype=np.float32), np.array([0.85], dtype=np.float32), 0.0)
    assert len(a0) == 1 and a0[0]["track_id"] == 1
    # Frame 1: moves slightly right, confidence drops to low_thresh band -> Stage 2 keeps same track_id=1!
    a1 = trk.update(np.array([[110, 100, 190, 300]], dtype=np.float32), np.array([0.30], dtype=np.float32), 0.25)
    assert len(a1) == 1 and a1[0]["track_id"] == 1
    # Frame 2: second distinct person enters far right -> track_id=2
    a2 = trk.update(
        np.array([[120, 100, 200, 300], [800, 200, 880, 420]], dtype=np.float32),
        np.array([0.82, 0.78], dtype=np.float32),
        0.50,
    )
    assert [r["track_id"] for r in a2] == [1, 2]
    assert zone_from_box([5, 100, 40, 300], 1000, 1000) == "scene_edge"
    assert zone_from_box([450, 450, 550, 600], 1000, 1000) == "center_midground"


def test_c2_faithfulness_auditor_privacy_and_strict_causality():
    row = EventTableRow(
        track_id=3, start_sec=2.0, end_sec=6.0,
        action="person_talks_on_phone", action_conf=0.85,
        object_interaction="phone", object_conf=0.88,
        clothing="blue", carry_items=["holding_phone"], zone="center_midground", n_ticks=4,
    )
    cap = render_event_caption_template(row)
    aud = audit_caption_faithfulness(cap, row)
    assert aud["faithful"] and aud["unsupported_details"] == [] and aud["privacy_violations"] == []

    # Hallucinated vehicle + demographic leak must BOTH be caught!
    bad = "A young man in a red top is entering a vehicle."
    aud_bad = audit_caption_faithfulness(bad, row)
    assert not aud_bad["faithful"]
    assert "vehicle" in aud_bad["unsupported_details"]
    assert "red" in aud_bad["unsupported_details"]
    assert "man" in aud_bad["privacy_violations"]

    # Unknown action must require "unclear"
    unk_row = EventTableRow(
        track_id=5, start_sec=0.0, end_sec=4.0,
        action="unknown", action_conf=0.25,
        object_interaction="unknown", object_conf=0.30,
        clothing="unknown", carry_items=[], zone="scene", n_ticks=4,
    )
    unk_cap = render_event_caption_template(unk_row)
    assert "unclear" in unk_cap.lower()
    assert audit_caption_faithfulness(unk_cap, unk_row)["faithful"]
    assert not audit_caption_faithfulness("Person #5 is standing up.", unk_row)["faithful"]

    # Interval summary
    summ = summarize_interval_from_event_table([row, unk_row], 0.0, 10.0)
    assert summ["n_people"] == 2 and summ["unsupported_details"] == 0

    # Neural C2 causality & gradient check
    tok = C2WordTokenizer.fit([cap.replace("#3", "#ID"), unk_cap.replace("#5", "#ID")])
    cfg = C2Config(vocab_size=len(tok.itos), d_model=32, num_heads=4, num_layers=1)
    model = C2EvidenceCaptionDecoder(cfg)
    assert verify_c2_strict_causality(model, seq_len=10) < 1e-5
    slots = torch.tensor([encode_event_row_slots(row)], dtype=torch.long)
    toks = torch.tensor([tok.encode(cap.replace("#3", "#ID"))], dtype=torch.long)
    loss = model(slots, toks[:, :-1]).mean()
    loss.backward()
    assert sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None) > 0.0
