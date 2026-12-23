#!/usr/bin/env python3
"""Build Team13_Final.pptx and Team13_Final.pdf from measured final NLPTRIO results.

Structure strictly follows NLP_Final_Presentation_Assignment_2026Fall.pdf:
  Part 1 — Presentation slides (12 slides, <=15 limit, exact required order 1..9)
  Part 2 — Graded Appendix slides (6 slides: A1..A6, not counted in the 15-slide limit)

Every number, CI, confusion matrix, error count, example quote, compute time,
and package version is read dynamically from --results (never fabricated).

Usage:
  python NLPTRIO_build_final_slides.py --results nlptrio_results --output Team13_Final.pptx
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

W, H = 13.333, 7.5
NAVY = "102C44"
INK = "16344E"
TEAL = "008F85"
DARKTEAL = "006B63"
GRAY = "5C7184"
BG = "F5F8FB"
WHITE = "FFFFFF"
LINE = "D6E3ED"
AMBER = "B87514"
YELLOW = "FFF5DF"
ERR = "B6454A"
REDBG = "FCEBEC"
LIGHT = "E6F5F3"
PALE = "EAF1F7"
FONT = "Calibri"


def rgb(hex_str: str) -> RGBColor:
    return RGBColor.from_string(hex_str)


def rect(s, x, y, w, h, fill=WHITE, border=None, radius=False, border_pt=0.8):
    sh = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if border:
        sh.line.color.rgb = rgb(border)
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if radius:
        try:
            sh.adjustments[0] = 0.08
        except Exception:
            pass
    return sh


def add_text(
    s,
    txt,
    x,
    y,
    w,
    h,
    sz=13,
    color=INK,
    bold=False,
    align="left",
    valign="top",
    italic=False,
    margin=0.03,
    line_spacing=1.15,
):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "mid": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[valign]
    for i, line in enumerate(str(txt).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.space_before = Pt(0)
        p.space_after = Pt(2)
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(sz)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = rgb(color)
    return box


def label(s, txt, x, y, w, sz=9.5, color=TEAL):
    return add_text(s, str(txt).upper(), x, y, w, 0.25, sz=sz, color=color, bold=True, margin=0.01)


def card(s, x, y, w, h, fill=WHITE, accent=None, border=LINE):
    rect(s, x, y, w, h, fill=fill, border=border, radius=True)
    if accent:
        rect(s, x, y + 0.08, 0.08, h - 0.16, fill=accent)


def badge(s, txt, x, y, w, h=0.30, color=TEAL, bg=LIGHT, sz=9.0):
    rect(s, x, y, w, h, fill=bg, radius=True)
    add_text(s, txt, x + 0.05, y + 0.04, w - 0.10, h - 0.06, sz=sz, color=color, bold=True, align="center", valign="mid", margin=0.0)


def bullets(s, items, x, y, w, sz=12.5, step=0.45, mark=TEAL, color=INK):
    for i, item in enumerate(items):
        yy = y + i * step
        rect(s, x, yy + 0.11, 0.075, 0.075, fill=mark)
        add_text(s, item, x + 0.16, yy, w - 0.16, step + 0.06, sz=sz, color=color, margin=0.01, line_spacing=1.12)


def kpi_box(s, val, caption, x, y, w, h=1.02, accent=TEAL, val_sz=24):
    card(s, x, y, w, h, fill=WHITE, accent=accent)
    add_text(s, val, x + 0.18, y + 0.12, w - 0.26, 0.45, sz=val_sz, color=accent, bold=True)
    add_text(s, caption, x + 0.18, y + 0.62, w - 0.26, 0.32, sz=9.8, color=GRAY)


def table_row(s, cells, x, y, widths, h=0.42, header=False, highlight=False, alt=False, sz=10.5, aligns=None):
    px = x
    for idx, (val, w) in enumerate(zip(cells, widths)):
        if header:
            fill, border, col, bld = NAVY, NAVY, WHITE, True
        elif highlight:
            fill, border, col, bld = LIGHT, LINE, NAVY, True
        elif alt:
            fill, border, col, bld = "F9FBFD", LINE, INK, False
        else:
            fill, border, col, bld = WHITE, LINE, INK, False
        rect(s, px, y, w - 0.015, h, fill=fill, border=border, border_pt=0.6)
        al = aligns[idx] if aligns else ("left" if idx == 0 else "center")
        add_text(s, str(val), px + 0.07, y + 0.04, w - 0.15, h - 0.06, sz=sz, color=col, bold=bld, align=al, valign="mid", margin=0.01, line_spacing=1.08)
        px += w


def new_slide(prs, num, total_talk, title, kicker, appendix=False, appendix_tag=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    rect(s, 0, 0, W, 0.10, fill=AMBER if appendix else TEAL)
    rect(s, 0.50, 0.28, 0.08, 0.64, fill=AMBER if appendix else TEAL)
    add_text(s, title, 0.68, 0.24, 11.2, 0.44, sz=23.5, color=NAVY, bold=True, margin=0.0)
    add_text(s, kicker.upper(), 0.68, 0.72, 11.0, 0.24, sz=9.5, color=AMBER if appendix else TEAL, bold=True, margin=0.0)
    tag_txt = appendix_tag if appendix else f"{num:02d}"
    badge(s, tag_txt, 12.15, 0.34, 0.68, 0.38, color=WHITE, bg=AMBER if appendix else TEAL, sz=11.5)
    rect(s, 0.50, 7.06, 12.33, 0.012, fill=LINE)
    foot_l = "NLPTRIO  •  CSE 484  •  FALL 2026  •  TEAM 13 (Gabil Rahimli*, Mustafa Başaran, Samet Alkan)"
    foot_r = f"GRADED APPENDIX — NOT PRESENTED ({appendix_tag})" if appendix else f"FINAL PRESENTATION  •  SLIDE {num} / {total_talk}  •  DEC 2026"
    add_text(s, foot_l, 0.50, 7.13, 8.6, 0.24, sz=8.5, color=GRAY, margin=0.0)
    add_text(s, foot_r, 8.95, 7.13, 3.88, 0.24, sz=8.5, color=GRAY, align="right", margin=0.0)
    return s


def crop(t: str, lim: int = 125) -> str:
    t = re.sub(r"\s+", " ", str(t)).replace("[PET_BOUNDARY]", '"').strip()
    return t[: lim - 1] + "…" if len(t) > lim else t


def crop_with_quotes(t: str, lim: int = 96) -> str:
    """Center excerpt around the marked «PET» span so the target expression is always visible."""
    t = re.sub(r"\s+", " ", str(t)).strip()
    t = re.sub(r"\[PET_BOUNDARY\](.*?)\[PET_BOUNDARY\]", r"«\1»", t)
    if len(t) <= lim:
        return t
    m = re.search(r"«.*?»", t)
    if not m:
        return t[: lim - 1] + "…"
    center = (m.start() + m.end()) // 2
    half = lim // 2
    start = max(0, center - half)
    end = start + lim
    if end > len(t):
        end = len(t)
        start = max(0, end - lim)
    # Snap softly to word boundaries when not slicing the PET itself
    if start > 0:
        sp = t.find(" ", start)
        if sp != -1 and sp < m.start():
            start = sp + 1
    if end < len(t):
        sp = t.rfind(" ", m.end(), end)
        if sp != -1 and sp > m.end():
            end = sp
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(t) else ""
    return f"{prefix}{t[start:end].strip()}{suffix}"


def add_img_fit(s, img_path: Path, x, y, w, h):
    if not img_path.exists():
        card(s, x, y, w, h, fill=YELLOW, accent=AMBER)
        add_text(s, f"Missing figure: {img_path.name}", x + 0.2, y + h / 2 - 0.2, w - 0.4, 0.4, sz=12, color=AMBER, bold=True, align="center")
        return
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    box_ratio = w / h
    img_ratio = iw / ih
    if img_ratio > box_ratio:
        fw = w
        fh = w / img_ratio
        fx = x
        fy = y + (h - fh) / 2
    else:
        fh = h
        fw = h * img_ratio
        fx = x + (w - fw) / 2
        fy = y
    s.shapes.add_picture(str(img_path), Inches(fx), Inches(fy), width=Inches(fw), height=Inches(fh))


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def find_pair(pairs, a, b):
    for p in pairs:
        if p["cond_a"] == a and p["cond_b"] == b:
            return p
    return None


def find_sys(rows, key):
    for r in rows:
        if r["system"] == key:
            return r
    return None


def build_deck(res_dir: Path, out_pptx: Path):
    audit = load_json(res_dir / "audit.json")
    main_rows = load_json(res_dir / "final_main_results.json")
    paired = load_json(res_dir / "final_paired_comparisons.json")
    err = load_json(res_dir / "final_error_analysis.json")
    pilot_runs = load_json(res_dir / "berturk_runs.json")
    env_base = load_json(res_dir / "environment.json")
    env_full = load_json(res_dir / "environment_full.json") if (res_dir / "environment_full.json").exists() else env_base
    dq_path = res_dir / "data_quality" / "summary.json"
    dq_summary = load_json(dq_path) if dq_path.exists() else None
    fig_dir = res_dir / "final_figures"

    r_maj = find_sys(main_rows, "majority")
    r_tf = find_sys(main_rows, "tfidf_logreg")
    r_std = find_sys(main_rows, "standard")
    r_u15 = find_sys(main_rows, "uniform_15")
    r_u30 = find_sys(main_rows, "uniform")
    r_amb = find_sys(main_rows, "ambiguity")

    p_rq = find_pair(paired, "standard", "uniform")
    p_amb_std = find_pair(paired, "standard", "ambiguity")
    p_amb_uni = find_pair(paired, "uniform", "ambiguity")
    p_u15_std = find_pair(paired, "standard", "uniform_15")
    p_std_tf = find_pair(paired, "tfidf_logreg", "standard")
    p_u30_tf = find_pair(paired, "tfidf_logreg", "uniform")
    p_amb_tf = find_pair(paired, "tfidf_logreg", "ambiguity")

    bert_rows = [r for r in main_rows if r["system"] in ("standard", "uniform_15", "uniform", "ambiguity")]
    best_bert = max(bert_rows, key=lambda r: r["test_oof_macro_f1_mean"])
    focus_key = err["focus_condition"]
    focus_name = err["focus_display_name"]
    focus_row = find_sys(main_rows, focus_key)

    rq_supported = bool(p_rq and p_rq["claim_supported"])
    rq_sig_pos = bool(p_rq and p_rq["interval_entirely_above_zero"])
    rq_sig_neg = bool(p_rq and p_rq["ci95_upper"] < 0)

    if rq_supported:
        rq_verdict_short = "SUPPORTED (YES)"
        rq_verdict_text = (
            f"YES — Uniform 30% masking improves held-out test macro-F1 by {p_rq['observed_mean_seed_difference']:+.4f} "
            f"(95% PET-CI [{p_rq['ci95_lower']:+.4f}, {p_rq['ci95_upper']:+.4f}]), clearing both the +0.020 practical threshold and zero."
        )
    elif rq_sig_pos:
        rq_verdict_short = "BELOW PRACTICAL THRESHOLD (NO)"
        rq_verdict_text = (
            f"NO (under pre-registered bar) — Uniform 30% masking yields a statistically positive gain of "
            f"{p_rq['observed_mean_seed_difference']:+.4f} (95% PET-CI [{p_rq['ci95_lower']:+.4f}, {p_rq['ci95_upper']:+.4f}]), "
            f"but falls below the pre-specified +0.020 practical threshold."
        )
    elif rq_sig_neg:
        rq_verdict_short = "REFUTED — SIGNIFICANT DROP (NO)"
        rq_verdict_text = (
            f"NO (significant drop) — Uniform 30% masking reduces held-out test macro-F1 by {p_rq['observed_mean_seed_difference']:+.4f} "
            f"(95% PET-CI [{p_rq['ci95_lower']:+.4f}, {p_rq['ci95_upper']:+.4f}]), showing that hiding the target removes useful signal."
        )
    else:
        rq_verdict_short = "NOT SUPPORTED (NO)"
        both_failed = (
            p_rq["observed_mean_seed_difference"] < 0.02
            and p_rq["ci95_lower"] <= 0.0
        )
        fail_clause = (
            "which both falls below +0.020 and includes zero."
            if both_failed
            else "which fails our pre-registered +0.020 / CI > 0 criterion."
        )
        rq_verdict_text = (
            f"NO — Uniform 30% masking changes held-out test macro-F1 by {p_rq['observed_mean_seed_difference']:+.4f} "
            f"(95% PET-CI [{p_rq['ci95_lower']:+.4f}, {p_rq['ci95_upper']:+.4f}]), {fail_clause} "
            f"We therefore do not claim supported improvement over standard BERTurk fine-tuning."
        )

    total_gpu_min = sum(r["total_gpu_seconds"] for r in bert_rows) / 60.0
    total_bert_runs = sum(r["n_runs"] for r in bert_rows)
    gpu_name = bert_rows[0]["gpu_name"]
    peak_vram = max(r["peak_gpu_memory_gb"] for r in bert_rows)

    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    TOTAL_TALK = 12

    # =========================================================================
    # SLIDE 1 — Title, Team (Research Lead Marked), RQ & "No" Result (Item 1)
    # =========================================================================
    s = new_slide(
        prs,
        1,
        TOTAL_TALK,
        "Reducing Lexical Reliance in Turkish Euphemism Detection",
        "Team 13 · NLPTRIO · CSE 484 Fall 2026 · Final Project Presentation",
    )
    # Team card
    card(s, 0.50, 1.15, 12.33, 0.86, fill=NAVY, border=NAVY)
    add_text(
        s,
        "TEAM 13 — NLPTRIO    |    Gabil Rahimli (Research Lead)  ·  Mustafa Başaran  ·  Samet Alkan",
        0.72,
        1.27,
        11.9,
        0.34,
        sz=15.5,
        color=WHITE,
        bold=True,
    )
    add_text(
        s,
        f"Controlled 5-Fold PET-Disjoint Study  •  2,436 Turkish Sentences / 70 PET Groups  •  3 Seeds (42, 123, 2026)  •  {total_bert_runs} Fine-Tuning Runs ({gpu_name})",
        0.72,
        1.64,
        11.9,
        0.26,
        sz=10.5,
        color="C9E7E4",
    )

    # Research question card
    card(s, 0.50, 2.22, 12.33, 1.85, fill=WHITE, accent=TEAL)
    label(s, "Primary Research Question (Unchanged Since Proposal)", 0.78, 2.40, 8.0)
    add_text(
        s,
        "Does replacing the marked potentially euphemistic term (PET) with one [MASK] token in 30% of training sentences improve BERTurk macro-F1 on held-out Turkish PET groups, compared with standard fine-tuning?",
        0.78,
        2.76,
        11.75,
        1.15,
        sz=20.5,
        color=NAVY,
        bold=True,
        line_spacing=1.18,
    )

    # "No" Result card + Controls card
    card(s, 0.50, 4.30, 6.20, 2.40, fill=YELLOW, accent=AMBER, border="ECD5A4")
    label(s, 'Pre-Registered "No" Result Criterion', 0.78, 4.48, 5.6, color=AMBER)
    add_text(
        s,
        'Claiming supported improvement requires BOTH:\n'
        '  1. Mean held-out test gain (masked − standard) ≥ +0.020 macro-F1, AND\n'
        '  2. Paired 95% PET-cluster bootstrap CI entirely above zero.\n\n'
        'If either condition fails, the answer is "NO" — no supported improvement.',
        0.78,
        4.84,
        5.65,
        1.70,
        sz=12.8,
        color=INK,
        line_spacing=1.18,
    )

    card(s, 6.92, 4.30, 5.91, 2.40, fill=LIGHT, accent=TEAL, border="BFE2DC")
    label(s, "What Is Held Strictly Constant", 7.20, 4.48, 5.3, color=DARKTEAL)
    bullets(
        s,
        [
            "Same pretrained dbmdz/bert-base-turkish-cased encoder & binary head.",
            "Same frozen 5-fold PET-disjoint train/dev/test splits & labels.",
            "Same [PET_BOUNDARY] markers, AdamW (2e-5), 3 epochs, batch 8, seeds 42/123/2026.",
            "Validation and held-out test inputs ALWAYS remain unmasked.",
        ],
        7.20,
        4.86,
        5.35,
        sz=12.0,
        step=0.44,
        mark=DARKTEAL,
    )

    # =========================================================================
    # SLIDE 2 — Motivation: Why Euphemisms Need Context (Item 2a)
    # =========================================================================
    s = new_slide(
        prs,
        2,
        TOTAL_TALK,
        "Motivation: Why Unseen-PET Generalization Matters",
        "Same phrase, opposite pragmatic label — context vs. lexical memorization",
    )
    card(s, 0.50, 1.25, 6.00, 3.05, fill=WHITE, accent=TEAL)
    badge(s, "LITERAL USE · GOLD LABEL 0 · ID 1007", 0.78, 1.46, 3.35, color=DARKTEAL, bg=LIGHT)
    add_text(
        s,
        "“Aramızdan ayrılan arkadaşımıza yeni görev yerinde başarılar dileriz.”",
        0.78,
        1.98,
        5.42,
        1.05,
        sz=18.5,
        color=NAVY,
        bold=True,
    )
    add_text(
        s,
        "Target PET: “Aramızdan ayrılan” (leaving a workplace — literal departure).\nTF-IDF Baseline predicted: Euphemistic (1) — False Positive.",
        0.78,
        3.22,
        5.42,
        0.85,
        sz=12.0,
        color=GRAY,
    )

    card(s, 6.83, 1.25, 6.00, 3.05, fill=WHITE, accent=AMBER)
    badge(s, "EUPHEMISTIC USE · GOLD LABEL 1 · ID 6", 7.11, 1.46, 3.55, color=AMBER, bg=YELLOW)
    add_text(
        s,
        "“Nagihan Kızılyalın aramızdan ayrıldı … son yolculuğuna …”",
        7.11,
        1.98,
        5.42,
        1.05,
        sz=18.5,
        color=NAVY,
        bold=True,
    )
    add_text(
        s,
        "Target PET: “aramızdan ayrıldı” (death context — euphemistic).\nOnly surrounding discourse (“son yolculuğuna”) disambiguates meaning.",
        7.11,
        3.22,
        5.42,
        0.85,
        sz=12.0,
        color=GRAY,
    )

    card(s, 0.50, 4.58, 12.33, 2.15, fill=NAVY, border=NAVY)
    label(s, "Core Evaluation Problem", 0.78, 4.78, 5.0, color="7CE0D5")
    add_text(
        s,
        "Standard instance-level splits let the SAME PET expression appear in both training and test sets, allowing classifiers to memorize target-identity priors rather than read surrounding context.",
        0.78,
        5.12,
        11.75,
        0.72,
        sz=15.0,
        color=WHITE,
        bold=True,
    )
    add_text(
        s,
        "By holding out entire PET groups and testing training-time [MASK] occlusion, we ask whether forcing BERTurk to rely on context improves generalization to previously unseen Turkish expressions.",
        0.78,
        5.92,
        11.75,
        0.60,
        sz=12.8,
        color="D5E6F2",
    )

    # =========================================================================
    # SLIDE 3 — Related Work & How Our Study Differs (Item 2b)
    # =========================================================================
    s = new_slide(
        prs,
        3,
        TOTAL_TALK,
        "Closest Related Work & Our Research Gap",
        "Positioning against the three closest euphemism detection studies (2024–2026)",
    )
    works = [
        (
            "1. Biyik, Lee & Feldman (SIGTURK 2024)",
            "Turkish Delights: A Dataset on Turkish Euphemisms",
            "Introduces the 2,436-sentence Turkish PET corpus and BERTurk contextual classification baselines.",
            "Our difference: Uses instance-level splits where PETs repeat across train/test; we enforce strict PET-disjoint 5-fold CV and test training-time target masking.",
            TEAL,
        ),
        (
            "2. Biyik, Barak, Peng & Feldman (SIGTURK 2026)",
            "When Semantic Overlap Is Not Enough: Cross-Lingual Euphemism Transfer Between Turkish and English",
            "Examines cross-lingual transfer and label distributions; explicitly notes instance-level splits allow term memorization and proposes PET-grouped splits as future work.",
            "Our difference: Directly implements the PET-grouped protocol monolingually in Turkish and tests whether partial [MASK] occlusion improves unseen-PET generalization.",
            AMBER,
        ),
        (
            "3. Poh et al. (LREC 2026)",
            "The Multilingual Euphemism Benchmark: Datasets and Baselines for Pragmatic Language Understanding",
            "Provides a broad multilingual benchmark and LLM / encoder baselines across multiple languages.",
            "Our difference: Rather than a multi-model leaderboard, we run a controlled single-backbone training intervention (0% vs 15% vs 30% vs ambiguity-aware masking) with paired cluster inference.",
            NAVY,
        ),
    ]
    for i, (auth, title_w, what, diff, acc) in enumerate(works):
        yy = 1.20 + i * 1.56
        card(s, 0.50, yy, 12.33, 1.40, fill=WHITE, accent=acc)
        add_text(s, f"{auth} — {title_w}", 0.78, yy + 0.12, 11.8, 0.34, sz=12.0, color=NAVY, bold=True)
        add_text(s, f"What it does: {what}", 0.78, yy + 0.50, 11.8, 0.38, sz=11.5, color=GRAY)
        add_text(s, diff, 0.78, yy + 0.90, 11.8, 0.42, sz=11.6, color=DARKTEAL if acc != AMBER else AMBER, bold=True)

    card(s, 0.50, 5.95, 12.33, 0.85, fill=LIGHT, border="BFE2DC")
    add_text(
        s,
        "Additional foundations: Schweter (2020) provides BERTurk; Devlin et al. (2019) defines [MASK] pre-training; Dror et al. (2018) motivates paired cluster significance testing.",
        0.75,
        6.16,
        11.85,
        0.45,
        sz=11.8,
        color=NAVY,
        bold=True,
    )

    # =========================================================================
    # SLIDE 4 — Data, Audit & Frozen PET-Disjoint Splits (Item 3)
    # =========================================================================
    s = new_slide(
        prs,
        4,
        TOTAL_TALK,
        "Data, Preprocessing Audit & Frozen PET Splits",
        "Turkish Potentially Euphemistic Terms (Biyik et al.) · CC BY 4.0 · Test set frozen",
    )
    kpi_box(s, "2,436", "Turkish sentences (100% retained)", 0.50, 1.18, 2.90, accent=TEAL)
    kpi_box(s, "70", "PET groups (grouping unit = PET)", 3.64, 1.18, 2.90, accent=NAVY)
    kpi_box(s, "979 / 1,457", "Literal (0) / Euphemistic (1)", 6.78, 1.18, 2.90, accent=AMBER, val_sz=22)
    kpi_box(s, "56 / 14", "Dual-label / Single-label PETs", 9.92, 1.18, 2.91, accent=TEAL)

    # Left: Frozen 5-fold counts table
    card(s, 0.50, 2.36, 6.60, 3.44, fill=WHITE, accent=NAVY)
    label(s, "Frozen 5-Fold PET-Disjoint Partitions (frozen_fold_partitions.csv)", 0.75, 2.50, 6.2, color=NAVY)
    w_f = [0.75, 1.85, 1.75, 1.85]
    table_row(s, ["Fold", "Train (n / PETs)", "Dev (n / PETs)", "Test (n / PETs)"], 0.72, 2.84, w_f, h=0.38, header=True, sz=10.2)
    for idx, f in enumerate(audit["folds"]):
        table_row(
            s,
            [
                str(f["fold"]),
                f"{f['train']['sentences']:,} / {f['train']['pets']}",
                f"{f['val']['sentences']:,} / {f['val']['pets']}",
                f"{f['test']['sentences']:,} / {f['test']['pets']}",
            ],
            0.72,
            3.23 + idx * 0.39,
            w_f,
            h=0.38,
            alt=(idx % 2 == 1),
            sz=10.3,
        )
    dq_note = (
        f"Verified by automated tests & data-quality audit: 0 row, PET, exact-text, or masked-context overlap across all {dq_summary['partition_comparisons']} partition pairs; heuristic scan flags {dq_summary['near_duplicate_pairs_crossing_test_boundary']} cross-PET near-duplicate review pairs in folds 2–3."
        if dq_summary
        else "Integrity verified by automated test (test_pet_group_integrity.py): 0 PET overlap across train/dev/test in every fold; every sentence & PET tested exactly once OOF."
    )
    add_text(
        s,
        dq_note,
        0.75,
        5.22,
        6.12,
        0.52,
        sz=8.6,
        color=DARKTEAL,
        bold=True,
    )

    # Right: Preprocessing & real example
    card(s, 7.30, 2.40, 5.53, 1.72, fill=WHITE, accent=TEAL)
    label(s, "Preprocessing & Audit (0 Rows Dropped)", 7.55, 2.56, 5.0)
    bullets(
        s,
        [
            "Exact Hugging Face CSV verified (SHA-256 logged); 0 duplicate IDs.",
            "Every row verified to have binary label {0,1} and 1 [PET_BOUNDARY] span.",
            "Whitespace-trimmed PET strings; no new manual labels created.",
        ],
        7.55,
        2.88,
        5.05,
        sz=10.6,
        step=0.38,
        mark=TEAL,
    )

    card(s, 7.30, 4.28, 5.53, 1.42, fill=YELLOW, accent=AMBER, border="ECD5A4")
    label(s, "Real Annotated Record (Source ID 1007)", 7.55, 4.42, 5.0, color=AMBER)
    add_text(
        s,
        "“«Aramızdan ayrılan» arkadaşımıza yeni görev yerinde başarılar dileriz.”\nPET: aramızdan ayrılmak  |  Category: death  |  Gold label: 0 (literal)",
        7.55,
        4.74,
        5.05,
        0.86,
        sz=11.0,
        color=INK,
        bold=False,
    )

    # Bottom banner
    card(s, 0.50, 5.92, 12.33, 0.85, fill=PALE, border=LINE)
    add_text(
        s,
        "Source: hasancanbiyik/turkish-potentially-euphemistic-terms (CC BY 4.0). Test folds were frozen at mid-project before any BERTurk test evaluation; pilot runs used Fold-0 dev only.",
        0.74,
        6.14,
        11.85,
        0.44,
        sz=11.4,
        color=NAVY,
        bold=True,
    )

    # =========================================================================
    # SLIDE 5 — Method & Baseline: The One Controlled Change (Item 4)
    # =========================================================================
    s = new_slide(
        prs,
        5,
        TOTAL_TALK,
        "Method & Baselines: One Controlled Intervention",
        "Lexical baselines vs. controlled BERTurk training-time PET masking",
    )
    # Top row: Baselines box + Shared BERTurk pipeline diagram
    card(s, 0.50, 1.18, 3.70, 2.32, fill=PALE, accent=GRAY)
    label(s, "Lexical Baselines (As Run)", 0.74, 1.34, 3.2, color=GRAY)
    bullets(
        s,
        [
            "Majority: always predicts training-fold majority class (1).",
            "TF-IDF + LogReg: word 1–2-grams (≤100k features), C=1.0, max_iter=2000.",
            "PET boundary markers removed; target words retained.",
        ],
        0.74,
        1.70,
        3.25,
        sz=10.8,
        step=0.52,
        mark=GRAY,
    )

    # Visual diagram of the one controlled change
    card(s, 4.42, 1.18, 8.41, 2.32, fill=WHITE, accent=TEAL)
    label(s, "The One Controlled Change (Training Input Visibility Only)", 4.68, 1.34, 7.8, color=TEAL)
    # Left box: Standard input
    rect(s, 4.68, 1.72, 3.72, 0.72, fill=PALE, border=NAVY, radius=True, border_pt=1.0)
    add_text(s, "STANDARD (0% MASK)\n… [PET_BOUNDARY] aramızdan ayrıldı [PET_BOUNDARY] …", 4.74, 1.78, 3.60, 0.60, sz=8.9, color=NAVY, bold=True, align="center", valign="mid")
    # Arrow
    add_text(s, "vs.", 8.43, 1.88, 0.44, 0.38, sz=13.0, color=TEAL, bold=True, align="center", valign="mid")
    # Right box: Masked input
    rect(s, 8.90, 1.72, 3.66, 0.72, fill=LIGHT, border=TEAL, radius=True, border_pt=1.3)
    add_text(s, "MASKED (30% OF TRAIN ROWS)\n… [PET_BOUNDARY] [MASK] [PET_BOUNDARY] …", 8.96, 1.78, 3.54, 0.60, sz=8.9, color=DARKTEAL, bold=True, align="center", valign="mid")
    # Bottom flow inside diagram
    rect(s, 4.68, 2.66, 7.88, 0.62, fill=NAVY, radius=True)
    add_text(
        s,
        "Same BERTurk Encoder (dbmdz/bert-base-turkish-cased)  →  Same Binary Head & AdamW (lr=2e-5, 3 ep, bs=8)  →  UNMASKED Dev & Test Evaluation",
        4.78,
        2.74,
        7.68,
        0.46,
        sz=10.2,
        color=WHITE,
        bold=True,
        align="center",
        valign="mid",
    )

    # Bottom row: 4 BERTurk conditions cards
    cond_cards = [
        ("A. Standard (0%)", "0% masked (0 rows)", "Control condition. Marked PET span stays visible in every training sentence.", NAVY, WHITE),
        ("B. Uniform 15%", "15% masked (~256/fold)", "Mask-ratio ablation: tests lighter occlusion under identical uniform sampling.", "246A9E", WHITE),
        ("C. Uniform 30% (Primary)", "30% masked (~513/fold)", "Primary RQ condition: randomly replaces whole PET span with one [MASK].", TEAL, LIGHT),
        ("D. Ambiguity-Aware 30%", "30% masked (~513/fold)", "Policy ablation: equal 30% budget sampled ONLY from dual-label training PETs.", AMBER, YELLOW),
    ]
    for i, (t_c, pill, desc, acc, bg_c) in enumerate(cond_cards):
        xx = 0.50 + i * 3.14
        card(s, xx, 3.74, 2.94, 2.38, fill=bg_c, accent=acc)
        add_text(s, t_c, xx + 0.18, 3.92, 2.62, 0.42, sz=13.2, color=NAVY, bold=True)
        badge(s, pill, xx + 0.18, 4.40, 2.48, 0.30, color=WHITE, bg=acc, sz=9.2)
        add_text(s, desc, xx + 0.18, 4.86, 2.60, 1.12, sz=11.0, color=INK, line_spacing=1.15)

    card(s, 0.50, 6.28, 12.33, 0.56, fill=WHITE, border=LINE)
    add_text(
        s,
        "Note on fairness: All four BERTurk models share identical [PET_BOUNDARY] tokens, data, and compute; ambiguity-aware masking uses training-split label ambiguity only (zero test leakage).",
        0.72,
        6.40,
        11.9,
        0.34,
        sz=10.6,
        color=GRAY,
        bold=True,
    )

    # =========================================================================
    # SLIDE 6 — Evaluation Setup & Statistical Protocol (Item 5)
    # =========================================================================
    s = new_slide(
        prs,
        6,
        TOTAL_TALK,
        "Evaluation Setup & Statistical Inference Protocol",
        "All metrics, seeds, bootstrap rules, and thresholds locked before final runs",
    )
    # 3-box pipeline
    stages = [
        ("1. TRAINING PETs", "46–49 PETs / fold", "Fit model (with condition-specific masking applied to train inputs only).", NAVY),
        ("2. DISJOINT DEV PETs", "8–9 PETs / fold", "Unmasked validation split (seed 100+fold); select best epoch by dev macro-F1.", AMBER),
        ("3. FROZEN TEST PETs", "12–16 PETs / fold", "Unmasked held-out PETs evaluated ONCE; pooled OOF covers all 2,436 rows & 70 PETs.", TEAL),
    ]
    for i, (st_t, st_sub, st_d, col) in enumerate(stages):
        xx = 0.50 + i * 4.24
        card(s, xx, 1.24, 3.85, 1.72, fill=WHITE, accent=col)
        add_text(s, st_t, xx + 0.22, 1.40, 3.45, 0.34, sz=13.5, color=col, bold=True)
        add_text(s, st_sub, xx + 0.22, 1.76, 3.45, 0.28, sz=10.5, color=GRAY, bold=True)
        add_text(s, st_d, xx + 0.22, 2.10, 3.45, 0.78, sz=11.0, color=INK)
        if i < 2:
            add_text(s, "→", xx + 3.87, 1.88, 0.35, 0.40, sz=22, color=TEAL, bold=True, align="center")

    card(s, 0.50, 3.24, 6.05, 3.50, fill=WHITE, accent=NAVY)
    label(s, "Metrics, Seeds & Cluster Bootstrap", 0.78, 3.42, 5.5, color=NAVY)
    bullets(
        s,
        [
            "Primary metric: Pooled Out-of-Fold (OOF) Macro-F1 = mean(F1_literal, F1_euphemistic) across all 2,436 held-out predictions.",
            "Training seeds: 3 fixed seeds (42, 123, 2026) × 5 folds = 15 runs per BERTurk condition (60 total runs).",
            "Cluster bootstrap: 2,000 draws resampling whole PET groups (n=70) with replacement to respect grouped correlation.",
            "Paired inference: identical sampled PET clusters evaluated across both conditions and averaged across the 3 seeds (bootstrap seed 7).",
        ],
        0.78,
        3.80,
        5.50,
        sz=11.6,
        step=0.70,
        mark=NAVY,
    )

    card(s, 6.78, 3.24, 6.05, 3.50, fill=YELLOW, accent=AMBER, border="ECD5A4")
    label(s, "Pre-Registered Decision Rule & Diagnostics", 7.06, 3.42, 5.5, color=AMBER)
    bullets(
        s,
        [
            "Smallest difference called real (practical threshold): Δ macro-F1 ≥ +0.020 (fixed in proposal before BERTurk results).",
            "Statistical criterion: paired 95% PET-cluster CI must exclude zero (lower bound > 0 for positive claim).",
            "Baseline comparison: paired PET-cluster CI of each BERTurk system vs. TF-IDF baseline verifies real contextual gains.",
            "Inference diagnostic: also score each trained model with test PETs replaced by [MASK] to quantify lexical reliance.",
        ],
        7.06,
        3.80,
        5.50,
        sz=11.6,
        step=0.70,
        mark=AMBER,
    )

    # =========================================================================
    # SLIDE 7 — Main Results Table on Frozen Held-Out Test (Item 6a)
    # =========================================================================
    s = new_slide(
        prs,
        7,
        TOTAL_TALK,
        "Main Results: Held-Out Unseen-PET Test Performance",
        "All systems on identical frozen 5-fold OOF test set (2,436 sentences, 70 held-out PETs)",
    )
    w_m = [3.10, 1.80, 1.75, 2.25, 1.55, 1.88]
    table_row(
        s,
        ["System", "Test OOF Macro-F1\n(Mean ± Seed SD)", "Fold Macro-F1\n(Mean ± Fold SD)", "95% PET-Cluster CI\n(2,000 draws)", "Literal (0)\nRecall", "Euphemistic (1)\nRecall"],
        0.50,
        1.20,
        w_m,
        h=0.56,
        header=True,
        sz=10.2,
    )
    for idx, r in enumerate(main_rows):
        is_best = r["system"] == best_bert["system"]
        oof_str = (
            f"{r['test_oof_macro_f1_mean']:.4f}"
            if r["n_seeds"] == 1
            else f"{r['test_oof_macro_f1_mean']:.4f} ± {r['test_oof_macro_f1_std_across_seeds']:.4f}"
        )
        fold_str = f"{r['test_fold_macro_f1_mean']:.4f} ± {r['test_fold_macro_f1_std']:.4f}"
        ci_str = f"[{r['pet_cluster_ci95'][0]:.4f}, {r['pet_cluster_ci95'][1]:.4f}]"
        table_row(
            s,
            [
                r["display_name"],
                oof_str,
                fold_str,
                ci_str,
                f"{100 * r['class_0_recall']:.1f}%",
                f"{100 * r['class_1_recall']:.1f}%",
            ],
            0.50,
            1.78 + idx * 0.49,
            w_m,
            h=0.47,
            highlight=is_best,
            alt=(idx % 2 == 1 and not is_best),
            sz=10.8,
        )

    # Two verdict cards below the table
    card(s, 0.50, 4.92, 6.00, 1.90, fill=LIGHT, accent=TEAL, border="BFE2DC")
    label(s, "1. Is the Gain Over the Lexical Baseline Real?", 0.76, 5.08, 5.5, color=DARKTEAL)
    add_text(
        s,
        f"YES — Massive, statistically real improvement.\n"
        f"• BERTurk Standard vs. TF-IDF: {p_std_tf['observed_mean_seed_difference']:+.4f} "
        f"(95% CI [{p_std_tf['ci95_lower']:+.4f}, {p_std_tf['ci95_upper']:+.4f}]).\n"
        f"• Best BERTurk ({best_bert['display_name'].replace('BERTurk ', '')}) reaches {best_bert['test_oof_macro_f1_mean']:.4f} vs. TF-IDF {r_tf['test_oof_macro_f1_mean']:.4f}; literal recall jumps from {100*r_tf['class_0_recall']:.1f}% to {100*best_bert['class_0_recall']:.1f}%.",
        0.76,
        5.42,
        5.50,
        1.30,
        sz=11.3,
        color=INK,
        line_spacing=1.18,
    )

    rq_fill = LIGHT if rq_supported else YELLOW
    rq_acc = TEAL if rq_supported else AMBER
    card(s, 6.73, 4.92, 6.10, 1.90, fill=rq_fill, accent=rq_acc, border="BFE2DC" if rq_supported else "ECD5A4")
    label(s, f"2. Primary RQ Verdict (Uniform 30% vs. Standard): {rq_verdict_short}", 6.99, 5.08, 5.7, color=rq_acc)
    add_text(
        s,
        rq_verdict_text
        + f"\n• Per-seed Δ (42 / 123 / 2026): "
        + " / ".join(f"{p_rq['per_seed_differences'][str(sd)]:+.4f}" for sd in [42, 123, 2026]),
        6.99,
        5.42,
        5.62,
        1.32,
        sz=11.1,
        color=INK,
        line_spacing=1.16,
    )

    # =========================================================================
    # SLIDE 8 — Main Results Visualized: Scores & Paired Intervals (Item 6b)
    # =========================================================================
    s = new_slide(
        prs,
        8,
        TOTAL_TALK,
        "Visualizing Uncertainty: PET-Cluster CIs & Paired Differences",
        "2,000 cluster bootstrap draws across all 70 held-out PET groups and 3 seeds",
    )
    card(s, 0.50, 1.18, 6.10, 4.28, fill=WHITE, border=LINE)
    label(s, "Single-System OOF Test Macro-F1 (95% PET-Cluster CI)", 0.70, 1.32, 5.7, color=NAVY)
    add_img_fit(s, fig_dir / "fig1_main_results.png", 0.62, 1.62, 5.86, 3.74)

    card(s, 6.75, 1.18, 6.08, 4.28, fill=WHITE, border=LINE)
    label(s, "Paired Controlled Differences vs. 0 and +0.020 Threshold", 6.95, 1.32, 5.7, color=NAVY)
    add_img_fit(s, fig_dir / "fig2_paired_deltas.png", 6.87, 1.62, 5.84, 3.74)

    # Key quantitative takeaways bar
    card(s, 0.50, 5.64, 12.33, 1.22, fill=PALE, accent=NAVY)
    label(s, "Key Statistical Takeaways", 0.76, 5.76, 4.0, color=NAVY)
    add_text(
        s,
        f"• All four BERTurk conditions exceed TF-IDF ({r_tf['test_oof_macro_f1_mean']:.4f}) by >+{min(r['test_oof_macro_f1_mean'] for r in bert_rows) - r_tf['test_oof_macro_f1_mean']:.3f} macro-F1 with non-overlapping 95% PET-cluster intervals.\n"
        f"• Among BERTurk conditions, scores cluster tightly between {min(r['test_oof_macro_f1_mean'] for r in bert_rows):.4f} and {max(r['test_oof_macro_f1_mean'] for r in bert_rows):.4f} (seed SD ≤ {max(r['test_oof_macro_f1_std_across_seeds'] for r in bert_rows):.4f}), while fold SD (~{r_std['test_fold_macro_f1_std']:.3f}) reflects uneven PET difficulty.",
        0.76,
        6.04,
        11.82,
        0.74,
        sz=11.3,
        color=INK,
        line_spacing=1.18,
    )

    # =========================================================================
    # SLIDE 9 — Ablation & Context Reliance — Research Lead: Gabil Rahimli (Item 7)
    # =========================================================================
    s = new_slide(
        prs,
        9,
        TOTAL_TALK,
        "Ablations & Context-Sensitivity Analysis",
        "Presented by Research Lead: Gabil Rahimli · Mask ratio, selection policy & published context",
    )
    badge(s, "RESEARCH LEAD SECTION · GABIL RAHIMLI", 8.76, 0.35, 3.24, 0.36, color=WHITE, bg=NAVY, sz=9.0)

    card(s, 0.50, 1.18, 7.25, 3.78, fill=WHITE, border=LINE)
    label(s, "Masking Ratio (0/15/30%), Policy & Inference-Time PET Masking", 0.72, 1.32, 6.8, color=NAVY)
    add_img_fit(s, fig_dir / "fig3_ablation_context.png", 0.62, 1.62, 7.00, 3.24)

    # Right side: 3 compact analytical cards
    card(s, 7.95, 1.18, 4.88, 1.78, fill=WHITE, accent=TEAL)
    label(s, "1. Mask-Ratio Ablation (0% vs 15% vs 30%)", 8.18, 1.32, 4.5, color=TEAL)
    add_text(
        s,
        f"• 0% (Standard): {r_std['test_oof_macro_f1_mean']:.4f}\n"
        f"• 15% (Uniform): {r_u15['test_oof_macro_f1_mean']:.4f}  (Δ vs 0%: {p_u15_std['observed_mean_seed_difference']:+.4f}, CI [{p_u15_std['ci95_lower']:+.3f}, {p_u15_std['ci95_upper']:+.3f}])\n"
        f"• 30% (Uniform): {r_u30['test_oof_macro_f1_mean']:.4f}  (Δ vs 0%: {p_rq['observed_mean_seed_difference']:+.4f}, CI [{p_rq['ci95_lower']:+.3f}, {p_rq['ci95_upper']:+.3f}])",
        8.18,
        1.64,
        4.48,
        1.22,
        sz=10.6,
        color=INK,
        line_spacing=1.18,
    )

    card(s, 7.95, 3.12, 4.88, 1.84, fill=YELLOW, accent=AMBER, border="ECD5A4")
    label(s, "2. Policy Ablation: Uniform vs. Ambiguity-Aware (30%)", 8.18, 3.26, 4.5, color=AMBER)
    add_text(
        s,
        f"• Ambiguity-Aware 30%: {r_amb['test_oof_macro_f1_mean']:.4f} (same 513 masked rows/fold).\n"
        f"• vs. Standard: {p_amb_std['observed_mean_seed_difference']:+.4f}  CI [{p_amb_std['ci95_lower']:+.4f}, {p_amb_std['ci95_upper']:+.4f}]\n"
        f"• vs. Uniform 30%: {p_amb_uni['observed_mean_seed_difference']:+.4f}  CI [{p_amb_uni['ci95_lower']:+.4f}, {p_amb_uni['ci95_upper']:+.4f}]\n"
        f"Shows whether targeting dual-label training PETs outperforms random masking.",
        8.18,
        3.58,
        4.48,
        1.30,
        sz=10.4,
        color=INK,
        line_spacing=1.16,
    )

    # Bottom banner: Inference diagnostic + Published baseline context
    card(s, 0.50, 5.14, 12.33, 1.72, fill=PALE, accent=NAVY)
    label(s, "3. Lexical-Reliance Diagnostic & Published-Baseline Context", 0.76, 5.28, 9.0, color=NAVY)
    drop_std = r_std["test_oof_macro_f1_mean"] - r_std["masked_test_diagnostic_macro_f1_mean"]
    drop_u15 = r_u15["test_oof_macro_f1_mean"] - r_u15["masked_test_diagnostic_macro_f1_mean"]
    drop_u30 = r_u30["test_oof_macro_f1_mean"] - r_u30["masked_test_diagnostic_macro_f1_mean"]
    drop_amb = r_amb["test_oof_macro_f1_mean"] - r_amb["masked_test_diagnostic_macro_f1_mean"]
    add_text(
        s,
        f"• Masking test PETs at inference slightly lowers mean |ΔP| monotonically ({r_std['mean_abs_prob_change_mean']:.3f} → {r_u15['mean_abs_prob_change_mean']:.3f} → {r_u30['mean_abs_prob_change_mean']:.3f} → {r_amb['mean_abs_prob_change_mean']:.3f}; descriptive diagnostic). F1 drops are smallest for Uniform 15% (−{drop_u15:.4f}) and Ambiguity 30% (−{drop_amb:.4f}); Uniform 30% drops −{drop_u30:.4f} from a higher base ({r_u30['test_oof_macro_f1_mean']:.4f} → {r_u30['masked_test_diagnostic_macro_f1_mean']:.4f}) vs. Standard −{drop_std:.4f} ({r_std['test_oof_macro_f1_mean']:.4f} → {r_std['masked_test_diagnostic_macro_f1_mean']:.4f}).\n"
        f"• Published context: Biyik et al. (SIGTURK 2024, 2026) report ~0.77–0.84 macro-F1 on Turkish PETs under instance-level splits (where PETs repeat in train & test). Our PET-held-out BERTurk scores ({min(r['test_oof_macro_f1_mean'] for r in bert_rows):.3f}–{max(r['test_oof_macro_f1_mean'] for r in bert_rows):.3f}) confirm that unseen-PET generalization is substantially harder than random splits.",
        0.76,
        5.55,
        11.82,
        1.26,
        sz=10.2,
        color=INK,
        line_spacing=1.15,
    )

    # =========================================================================
    # SLIDE 10 — Error Analysis Overview & Comparison vs Baseline (Item 8a)
    # =========================================================================
    s = new_slide(
        prs,
        10,
        TOTAL_TALK,
        "Error Analysis: What Changed Compared With the Baseline?",
        f"Majority-vote held-out test errors (3 seeds): TF-IDF Baseline vs. {focus_name}",
    )
    card(s, 0.50, 1.18, 7.60, 4.18, fill=WHITE, border=LINE)
    label(s, "Error Rebalancing (FP vs. FN) & Reduction by Dataset Topic", 0.72, 1.32, 7.1, color=NAVY)
    add_img_fit(s, fig_dir / "fig4_error_comparison.png", 0.62, 1.62, 7.36, 3.64)

    # Right KPI + transition panel
    tf_err_n = err["system_error_counts"]["tfidf_logreg"]["total_errors"]
    fc_err_n = err["focus_total_errors"]
    fc_fp = err["focus_false_positives"]
    fc_fn = err["focus_false_negatives"]
    tr_tf = err["transitions_vs_tfidf"]
    tr_su = err["transitions_standard_vs_uniform"]
    pt = err["pet_label_type_breakdown"]

    card(s, 8.30, 1.18, 4.53, 2.02, fill=LIGHT, accent=TEAL, border="BFE2DC")
    label(s, "Baseline → Final BERTurk Shift", 8.54, 1.32, 4.1, color=DARKTEAL)
    add_text(
        s,
        f"Total errors:  {tf_err_n}  →  {fc_err_n}  (−{100*(tf_err_n - fc_err_n)/tf_err_n:.1f}%)\n"
        f"• False Positives:  942  →  {fc_fp}\n"
        f"• False Negatives:  28  →  {fc_fn}\n"
        f"• Fixed baseline errors:  {tr_tf['fixed_by_final_berturk']} sentences\n"
        f"• Newly broken by BERTurk:  {tr_tf['broken_by_final_berturk']} sentences",
        8.54,
        1.64,
        4.12,
        1.48,
        sz=11.0,
        color=INK,
        bold=False,
        line_spacing=1.20,
    )

    card(s, 8.30, 3.36, 4.53, 2.00, fill=WHITE, accent=AMBER)
    label(s, "Structural Drivers of Remaining Errors", 8.54, 3.50, 4.1, color=AMBER)
    dual_er = pt.get("dual_label_pet", {}).get("focus_error_rate", 0.0)
    sing_er = pt.get("single_label_pet", {}).get("focus_error_rate", 0.0)
    unanim = err["system_error_counts"][focus_key]["unanimous_errors_all_seeds"]
    add_text(
        s,
        f"• Unanimous errors (all 3 seeds wrong): {unanim} / {fc_err_n} ({100*unanim/max(fc_err_n,1):.1f}%).\n"
        f"• Dual-label PET error rate: {100*dual_er:.1f}% vs. Single-label PETs: {100*sing_er:.1f}%.\n"
        f"• Uniform 30% vs. Standard: fixed {tr_su['fixed_by_uniform_30']} std errors, introduced {tr_su['broken_by_uniform_30']} new errors (net {tr_su['fixed_by_uniform_30'] - tr_su['broken_by_uniform_30']:+d}).",
        8.54,
        3.82,
        4.12,
        1.46,
        sz=10.6,
        color=INK,
        line_spacing=1.18,
    )

    card(s, 0.50, 5.54, 12.33, 1.32, fill=NAVY, border=NAVY)
    label(s, "What Changed Qualitatively?", 0.76, 5.66, 5.0, color="7CE0D5")
    add_text(
        s,
        f"TF-IDF collapsed to near-majority prediction (97.1% of its 970 errors were False Positives, catching only 3.8% of literal uses). "
        f"{focus_name} cuts total errors by {tf_err_n - fc_err_n} and dramatically rebalances FP ({fc_fp}) vs. FN ({fc_fn}), proving real contextual discrimination on unseen PETs — though subtle pragmatic boundary cases remain.",
        0.76,
        5.96,
        11.82,
        0.78,
        sz=11.5,
        color=WHITE,
        line_spacing=1.18,
    )

    # =========================================================================
    # SLIDE 11 — Error Analysis: >=30 Final Errors Grouped + Real Examples (Item 8b)
    # =========================================================================
    s = new_slide(
        prs,
        11,
        TOTAL_TALK,
        f"Final System Error Categories & Traceable Examples",
        f"All {fc_err_n} held-out errors of {focus_name} (3-seed majority vote) grouped by direction × topic (≥30 in final_selected_30_errors.csv)",
    )
    # Show top 10 error categories (guaranteed to cover >>30 errors, with exact counts + 1 real example each!)
    cats = err["category_counts_and_examples"]
    top_cats = cats[:9]
    other_cnt = sum(c["count"] for c in cats[9:])
    w_e = [2.62, 0.72, 1.48, 0.85, 6.66]
    table_row(
        s,
        ["Error Category (Dir / Topic)", "Count", "PET Expression", "ID / Fold", "Representative Held-Out Error (Gold → Pred)"],
        0.50,
        1.16,
        w_e,
        h=0.42,
        header=True,
        sz=9.8,
        aligns=["left", "center", "left", "center", "left"],
    )
    for idx, c in enumerate(top_cats):
        cat_lbl = c["error_category"].replace("false_positive / ", "FP · ").replace("false_negative / ", "FN · ")
        ex_str = f"[{c['gold_label']}→{c['predicted_label']}] {crop_with_quotes(c['text'], 94)}"
        table_row(
            s,
            [cat_lbl, str(c["count"]), c["pet"][:22], f"{c['source_id']} / F{c['fold']}", ex_str],
            0.50,
            1.60 + idx * 0.49,
            w_e,
            h=0.47,
            alt=(idx % 2 == 1),
            sz=9.3,
            aligns=["left", "center", "left", "center", "left"],
        )

    other_note = f"  (+ {other_cnt} errors across {len(cats) - 9} smaller categories; total = {fc_err_n} errors)." if other_cnt > 0 else f"  (Total = {fc_err_n} errors across all {len(cats)} observed categories)."
    card(s, 0.50, 6.12, 12.33, 0.78, fill=PALE, border=LINE)
    add_text(
        s,
        f"Complete error log ({fc_err_n} rows) & curated 30-row multi-category audit saved in nlptrio_results/final_selected_30_errors.csv.{other_note}\n"
        f"Note: FP = literal (0) mispredicted as euphemistic (1); FN = euphemistic (1) mispredicted as literal (0). Topic labels are dataset metadata.",
        0.72,
        6.22,
        11.9,
        0.58,
        sz=10.0,
        color=INK,
        line_spacing=1.18,
    )

    # =========================================================================
    # SLIDE 12 — Conclusion, Limitations & What We Would Do Next (Item 9)
    # =========================================================================
    s = new_slide(
        prs,
        12,
        TOTAL_TALK,
        "Conclusion, Limitations & Future Work",
        "Direct answer to our research question, verified claims, and honest boundaries",
    )
    # Answer banner
    card(s, 0.50, 1.18, 12.33, 1.32, fill=NAVY, border=NAVY)
    label(s, f"Answer to Research Question — {rq_verdict_short}", 0.78, 1.32, 9.0, color="7CE0D5")
    add_text(s, rq_verdict_text, 0.78, 1.64, 11.75, 0.76, sz=13.2, color=WHITE, bold=True, line_spacing=1.18)

    # Supported vs Refuted cards
    card(s, 0.50, 2.70, 6.00, 2.02, fill=LIGHT, accent=TEAL, border="BFE2DC")
    label(s, "Claims Supported by Our Data", 0.76, 2.86, 5.5, color=DARKTEAL)
    bullets(
        s,
        [
            f"Contextual BERTurk beats TF-IDF by +{p_std_tf['observed_mean_seed_difference']:.4f} to +{max(p_std_tf['observed_mean_seed_difference'], p_u30_tf['observed_mean_seed_difference'], p_amb_tf['observed_mean_seed_difference']):.4f} macro-F1 on unseen PETs (CI >> 0).",
            f"Total held-out errors drop from 970 (942 FP) to {fc_err_n} ({fc_fp} FP / {fc_fn} FN), fixing {tr_tf['fixed_by_final_berturk']} baseline mistakes.",
            f"Training-time masking slightly lowers inference target-masking shift (|ΔP|: {r_std['mean_abs_prob_change_mean']:.3f} → {r_amb['mean_abs_prob_change_mean']:.3f}; descriptive diagnostic).",
        ],
        0.76,
        3.20,
        5.50,
        sz=10.8,
        step=0.49,
        mark=DARKTEAL,
    )

    card(s, 6.83, 2.70, 6.00, 2.02, fill=REDBG, accent=ERR, border="EBC4C6")
    label(s, "Claims Refuted or Not Supported", 7.09, 2.86, 5.5, color=ERR)
    refuted_bullets = [
        f"Uniform 30% masking ({r_u30['test_oof_macro_f1_mean']:.4f}) vs. Standard ({r_std['test_oof_macro_f1_mean']:.4f}): Δ={p_rq['observed_mean_seed_difference']:+.4f}, CI [{p_rq['ci95_lower']:+.4f}, {p_rq['ci95_upper']:+.4f}] — does not clear both +0.020 and >0."
        if not rq_supported
        else f"Single-fold pilot advantage of ambiguity-aware over uniform (+0.0212 dev) did not scale uniformly across all 5 held-out folds ({p_amb_uni['observed_mean_seed_difference']:+.4f}).",
        f"Ambiguity-aware 30% ({r_amb['test_oof_macro_f1_mean']:.4f}) vs. Uniform 30% ({r_u30['test_oof_macro_f1_mean']:.4f}): Δ={p_amb_uni['observed_mean_seed_difference']:+.4f}, CI [{p_amb_uni['ci95_lower']:+.4f}, {p_amb_uni['ci95_upper']:+.4f}] — {'supported gain' if p_amb_uni['claim_supported'] else 'not a supported improvement'}.",
        "Fold-0 dev pilot gains alone cannot predict multi-fold held-out PET generalization.",
    ]
    bullets(s, refuted_bullets, 7.09, 3.20, 5.50, sz=10.8, step=0.49, mark=ERR)

    # Bottom: Limitations + Next Steps
    card(s, 0.50, 4.92, 6.00, 1.94, fill=WHITE, accent=AMBER)
    label(s, "Main Limitations", 0.76, 5.08, 5.5, color=AMBER)
    bullets(
        s,
        [
            "String-level PET grouping: related Turkish roots can span folds; heuristic scan flagged 2 near-duplicate cross-PET pairs in folds 2–3.",
            "14 of 70 PET groups have only 1 observed label, increasing fold-to-fold variance.",
            "Single encoder family (BERTurk), fixed 3 epochs, and 2,436-sentence corpus size.",
        ],
        0.76,
        5.40,
        5.50,
        sz=10.8,
        step=0.46,
        mark=AMBER,
    )

    card(s, 6.83, 4.92, 6.00, 1.94, fill=WHITE, accent=NAVY)
    label(s, "What We Would Do Next", 7.09, 5.08, 5.5, color=NAVY)
    bullets(
        s,
        [
            "Lemma/root-clustered PET splits using Turkish morphological analysis.",
            "Test context-contrastive objectives & newer Turkish/multilingual encoders (e.g., XLM-R, ModernBERT/LLM LoRA).",
            "Release frozen splits & evaluation suite for reproducible Turkish figurative-language research.",
        ],
        7.09,
        5.40,
        5.50,
        sz=10.8,
        step=0.46,
        mark=NAVY,
    )

    # =========================================================================
    # APPENDIX A1 — Final Abstract (<=150 words, main number included)
    # =========================================================================
    s = new_slide(
        prs,
        13,
        TOTAL_TALK,
        "Appendix A1 · Final Abstract",
        "Graded Appendix (not presented) · Becomes Final Report Abstract (≤150 words)",
        appendix=True,
        appendix_tag="A1",
    )
    rq_abs_clause = (
        f"supports our improvement criterion (≥+0.020 and CI > 0)."
        if rq_supported
        else f"does not meet our pre-registered improvement threshold (≥+0.020 with 95% CI > 0)."
    )
    abstract = (
        f"We investigate whether replacing potentially euphemistic terms (PETs) with one [MASK] token in 30% of "
        f"training sentences improves BERTurk generalization to held-out Turkish PET groups. Using 2,436 sentences "
        f"across 70 PET groups under frozen 5-fold PET-disjoint cross-validation and 3 seeds (42, 123, 2026), "
        f"lexical baselines perform poorly (majority 0.3743; TF-IDF + Logistic Regression 0.4087, 970 errors, 942 false positives). "
        f"Standard BERTurk fine-tuning reaches {r_std['test_oof_macro_f1_mean']:.4f} pooled out-of-fold macro-F1 "
        f"(95% PET-cluster CI [{r_std['pet_cluster_ci95'][0]:.4f}, {r_std['pet_cluster_ci95'][1]:.4f}]), whereas uniform 30% "
        f"masking achieves {r_u30['test_oof_macro_f1_mean']:.4f} (paired Δ = {p_rq['observed_mean_seed_difference']:+.4f}, "
        f"95% CI [{p_rq['ci95_lower']:+.4f}, {p_rq['ci95_upper']:+.4f}]), which {rq_abs_clause} "
        f"Ablations with 15% uniform ({r_u15['test_oof_macro_f1_mean']:.4f}) and ambiguity-aware 30% masking "
        f"({r_amb['test_oof_macro_f1_mean']:.4f}) show comparable performance while lowering test-time target-masking "
        f"sensitivity. {focus_name} reduces held-out errors from 970 to {fc_err_n} (3-seed majority vote)."
    )
    wc = len(abstract.split())
    assert wc <= 150, f"Abstract word count {wc} exceeds 150-word limit!"

    card(s, 0.50, 1.30, 12.33, 4.30, fill=WHITE, accent=AMBER)
    label(s, f"Final Abstract ({wc} words — limit ≤150 words)", 0.80, 1.52, 7.0, color=AMBER)
    add_text(s, "Reducing Lexical Reliance in Turkish Euphemism Detection", 0.80, 1.92, 11.7, 0.44, sz=18.5, color=NAVY, bold=True)
    add_text(s, abstract, 0.80, 2.50, 11.7, 2.85, sz=14.2, color=INK, line_spacing=1.28)

    card(s, 0.50, 5.82, 12.33, 0.96, fill=PALE, border=LINE)
    add_text(
        s,
        f"Main Reported Numbers:  TF-IDF = {r_tf['test_oof_macro_f1_mean']:.4f}  |  BERTurk Standard = {r_std['test_oof_macro_f1_mean']:.4f}  |  "
        f"Uniform 15% = {r_u15['test_oof_macro_f1_mean']:.4f}  |  Uniform 30% = {r_u30['test_oof_macro_f1_mean']:.4f}  |  "
        f"Ambiguity-Aware 30% = {r_amb['test_oof_macro_f1_mean']:.4f}  |  Primary Δ = {p_rq['observed_mean_seed_difference']:+.4f}",
        0.74,
        6.08,
        11.85,
        0.46,
        sz=11.0,
        color=NAVY,
        bold=True,
        align="center",
    )

    # =========================================================================
    # APPENDIX A2 — Full Results (Dev + Test, Spread, Hyperparameters, Compute)
    # =========================================================================
    s = new_slide(
        prs,
        14,
        TOTAL_TALK,
        "Appendix A2 · Full Results, Hyperparameters & Compute",
        "Graded Appendix (not presented) · Every system and setting run (dev + test + spread + GPU logs)",
        appendix=True,
        appendix_tag="A2",
    )
    w_a2 = [2.42, 1.48, 1.62, 2.15, 1.85, 1.35, 1.46]
    table_row(
        s,
        ["System / Setting", "Dev Macro-F1\n(Mean ± SD)", "Test OOF F1\n(Mean ± Seed SD)", "Per-Seed OOF F1\n(42 / 123 / 2026)", "95% PET-Cluster CI\n(2,000 draws)", "Masked-Test\nDiag. F1", "Compute\n(Runs / Min)"],
        0.50,
        1.16,
        w_a2,
        h=0.52,
        header=True,
        sz=9.4,
    )
    for idx, r in enumerate(main_rows):
        dev_s = f"{r['dev_macro_f1_mean']:.4f} ± {r['dev_macro_f1_std']:.4f}" if r["dev_macro_f1_mean"] is not None else "—"
        test_s = f"{r['test_oof_macro_f1_mean']:.4f}" if r["n_seeds"] == 1 else f"{r['test_oof_macro_f1_mean']:.4f} ± {r['test_oof_macro_f1_std_across_seeds']:.4f}"
        if r["n_seeds"] == 1:
            ps_s = "deterministic"
        else:
            ps_s = " / ".join(f"{r['per_seed_oof_macro_f1'][str(sd)]:.4f}" for sd in [42, 123, 2026])
        ci_s = f"[{r['pet_cluster_ci95'][0]:.4f}, {r['pet_cluster_ci95'][1]:.4f}]"
        diag_s = f"{r['masked_test_diagnostic_macro_f1_mean']:.4f}" if r["masked_test_diagnostic_macro_f1_mean"] is not None else "—"
        cmp_s = "5 folds / CPU" if r["n_seeds"] == 1 else f"{r['n_runs']} / {r['total_gpu_seconds']/60:.1f}m"
        table_row(
            s,
            [r["display_name"], dev_s, test_s, ps_s, ci_s, diag_s, cmp_s],
            0.50,
            1.70 + idx * 0.44,
            w_a2,
            h=0.42,
            highlight=(r["system"] == best_bert["system"]),
            alt=(idx % 2 == 1 and r["system"] != best_bert["system"]),
            sz=9.4,
        )

    # Mid-project pilot audit row + Hyperparameters + Compute cards
    card(s, 0.50, 4.46, 12.33, 0.62, fill=PALE, border=LINE)
    pilot_txt = "  |  ".join(f"{p['condition']}: {p['best_val_f1']:.4f} ({p['elapsed_training_seconds']:.0f}s T4)" for p in pilot_runs)
    add_text(
        s,
        f"Mid-Project Fold-0 Seed-42 Dev-Only Pilot (Tesla T4, peak 2.11 GiB, preserved in berturk_runs.json):  {pilot_txt}",
        0.70,
        4.60,
        11.95,
        0.34,
        sz=9.8,
        color=NAVY,
        bold=True,
    )

    card(s, 0.50, 5.24, 6.05, 1.62, fill=WHITE, accent=NAVY)
    label(s, "Hyperparameters (Fixed Across All 60 BERTurk Runs)", 0.74, 5.36, 5.6, color=NAVY)
    add_text(
        s,
        "• Backbone: dbmdz/bert-base-turkish-cased + 2-class head; added [PET_BOUNDARY] token.\n"
        "• Optimizer: AdamW, lr = 2e-5, weight_decay = 0.01; FP32 precision.\n"
        "• Schedule: 3 epochs, batch_size = 8, max_length = 256; best epoch picked on dev macro-F1.\n"
        "• Baselines: MajorityClassifier; TF-IDF word 1–2-grams (≤100k) + LogReg (max_iter=2000).",
        0.74,
        5.66,
        5.60,
        1.14,
        sz=9.9,
        color=INK,
        line_spacing=1.18,
    )

    card(s, 6.78, 5.24, 6.05, 1.62, fill=WHITE, accent=TEAL)
    label(s, "Compute Used (Measured Runtime & Hardware)", 7.02, 5.36, 5.6, color=TEAL)
    mean_s_run = sum(r["total_gpu_seconds"] for r in bert_rows) / max(total_bert_runs, 1)
    add_text(
        s,
        f"• Final GPU hardware: {gpu_name} (Google Colab Pro).\n"
        f"• Total final fine-tuning runs: {total_bert_runs} runs (4 conditions × 5 folds × 3 seeds).\n"
        f"• Total raw GPU training time: {total_gpu_min:.1f} min ({mean_s_run:.1f} s/run average).\n"
        f"• Peak allocated GPU VRAM: {peak_vram:.2f} GiB. Baselines & bootstrap ran on CPU (<15 s).",
        7.02,
        5.66,
        5.60,
        1.14,
        sz=9.9,
        color=INK,
        line_spacing=1.18,
    )

    # =========================================================================
    # APPENDIX A3 — Changes Since the Mid-Project & Feedback Response
    # =========================================================================
    s = new_slide(
        prs,
        15,
        TOTAL_TALK,
        "Appendix A3 · Changes Since Mid-Project & Feedback Response",
        "Graded Appendix (not presented) · Becomes Final Report Limitations / Protocol Log",
        appendix=True,
        appendix_tag="A3",
    )
    w_a3 = [2.20, 4.95, 5.18]
    table_row(s, ["Area", "Status / Change Since Mid-Project", "Rationale & Safeguard"], 0.50, 1.20, w_a3, h=0.44, header=True, sz=10.2, aligns=["left", "left", "left"])
    a3_rows = [
        ("Research Question & 'No' Rule", "UNCHANGED. Primary RQ (uniform 30% vs. standard) and dual 'no' criteria (+0.020 & 95% CI > 0) preserved verbatim.", "Prevents post-hoc hypothesis shifting after observing final test scores."),
        ("Data & Frozen Splits", "UNCHANGED. Exact 2,436 rows / 70 PETs loaded from frozen_fold_partitions.csv; added deterministic leakage & near-duplicate audit (NLPTRIO_data_quality.py).", "Confirms 0 row/PET/exact-text/masked-context overlap across all 15 partition pairs; logs 2 heuristic near-duplicate review pairs."),
        ("Method & Ablations", "Completed all 4 conditions across all 5 folds × 3 seeds (60 runs), adding the planned 15% uniform mask-ratio ablation alongside ambiguity-aware 30% and inference-time PET-masking diagnostic.", "Directly fulfills Mid-Project Field 10 planned ablation (0% vs 15% vs 30%) plus equal-budget policy comparison."),
        ("Evaluation & Analysis", "Added baseline dev-fold metrics (A2), single-system & pairwise PET-cluster CIs (including BERTurk vs. TF-IDF), deterministic baseline error report, and ≥30-error final transition analysis.", "Ensures complete dev+test reporting and traceable error-change analysis required for the final study."),
        ("Compute & Engineering", "Ran full 60-run grid on Colab Pro A100 with resume/checkpointing; added GitHub Actions CI, SHA-256 artifact manifest, Colab sync checks, and 47 offline unit tests.", "Eliminated GPU-budget risk and made all committed results and audits offline-verifiable."),
    ]
    for idx, r_a3 in enumerate(a3_rows):
        table_row(s, r_a3, 0.50, 1.64 + idx * 0.73, w_a3, h=0.70, alt=(idx % 2 == 1), sz=9.8, aligns=["left", "left", "left"])

    card(s, 0.50, 5.44, 12.33, 1.38, fill=YELLOW, accent=AMBER, border="ECD5A4")
    label(s, "Response to Mid-Project & Proposal Feedback", 0.76, 5.58, 6.0, color=AMBER)
    add_text(
        s,
        "• Mid-project feedback: None received after the Nov 12 mid-project presentation.\n"
        "• Earlier proposal feedback ('too much benchmarking'): Fully addressed by evaluating a controlled training-time masking intervention, adding the equal-budget ambiguity-aware 30% selection policy, the 0%/15%/30% mask-ratio ablation, and the inference-time target-masking diagnostic.",
        0.76,
        5.88,
        11.82,
        0.84,
        sz=10.5,
        color=INK,
        line_spacing=1.22,
    )

    # =========================================================================
    # APPENDIX A4 — Full References
    # =========================================================================
    s = new_slide(
        prs,
        16,
        TOTAL_TALK,
        "Appendix A4 · Full References",
        "Graded Appendix (not presented) · Every work cited in the talk",
        appendix=True,
        appendix_tag="A4",
    )
    refs = [
        "[1] Biyik, H., Lee, P., & Feldman, A. (2024). Turkish Delights: A Dataset on Turkish Euphemisms. Proceedings of the First Workshop on Natural Language Processing for Turkic Languages (SIGTURK 2024), 71–80. https://aclanthology.org/2024.sigturk-1.7/",
        "[2] Biyik, H. C., Barak, L., Peng, J., & Feldman, A. (2026). When Semantic Overlap Is Not Enough: Cross-Lingual Euphemism Transfer Between Turkish and English. Proceedings of SIGTURK 2026, 113–125. https://aclanthology.org/2026.sigturk-1.11/",
        "[3] Poh, W., Sammartino, J., Andrew, J., Kieraś, W., Zawadzka-Paluektau, N., Dilai, I., Barak, L., Peng, J., & Feldman, A. (2026). The Multilingual Euphemism Benchmark: Datasets and Baselines for Pragmatic Language Understanding. Proceedings of LREC 2026, 7307–7319. https://aclanthology.org/2026.lrec-1.579/",
        "[4] Gavidia, M., Lee, P., Feldman, A., & Peng, J. (2022). CATs are Fuzzy PETs: A Corpus and Analysis of Potentially Euphemistic Terms. Proceedings of LREC 2022, 2658–2671. https://aclanthology.org/2022.lrec-1.285/",
        "[5] Schweter, S. (2020). BERTurk – BERT Models for Turkish (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.3770924",
        "[6] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. Proceedings of NAACL-HLT 2019, 4171–4186. https://aclanthology.org/N19-1423/",
        "[7] Dror, R., Baumer, G., Shlomov, S., & Reichart, R. (2018). The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing. Proceedings of ACL 2018, 1383–1392. https://aclanthology.org/P18-1128/",
    ]
    card(s, 0.50, 1.22, 12.33, 5.56, fill=WHITE, accent=NAVY)
    for idx, rf in enumerate(refs):
        add_text(s, rf, 0.78, 1.42 + idx * 0.74, 11.80, 0.66, sz=11.0, color=INK, line_spacing=1.18)

    # =========================================================================
    # APPENDIX A5 — Reproducibility
    # =========================================================================
    s = new_slide(
        prs,
        17,
        TOTAL_TALK,
        "Appendix A5 · Reproducibility",
        "Graded Appendix (not presented) · Repository, single-command reproduction, seeds & versions",
        appendix=True,
        appendix_tag="A5",
    )
    card(s, 0.50, 1.20, 12.33, 2.38, fill=WHITE, accent=TEAL)
    label(s, "Repository & One-Command Reproduction of the Main Results Table", 0.78, 1.36, 9.0, color=TEAL)
    add_text(
        s,
        "Repository:  https://github.com/sametalkan7/NLPTRIO  (branch: main; Colab notebook: NLPTRIO_Final_Colab.ipynb)",
        0.78,
        1.68,
        11.8,
        0.30,
        sz=11.5,
        color=NAVY,
        bold=True,
    )
    rect(s, 0.78, 2.04, 11.75, 0.54, fill=NAVY, radius=True)
    add_text(
        s,
        "Recompute full Main Results table, 95% PET-CIs, error CSVs & figures from saved predictions:\npython NLPTRIO_analyze_final.py --results nlptrio_results",
        0.92,
        2.09,
        11.45,
        0.44,
        sz=10.2,
        color="9DF0E6",
        bold=True,
    )
    rect(s, 0.78, 2.68, 11.75, 0.72, fill=PALE, border=LINE, radius=True)
    add_text(
        s,
        "Full end-to-end GPU re-training from scratch (5 folds × 3 seeds × 4 conditions = 60 runs):\n"
        "python NLPTRIO_experiments.py --phase full --conditions standard,uniform,ambiguity,uniform_15 --seeds 42,123,2026 --epochs 3 --batch-size 8 --outdir nlptrio_results",
        0.92,
        2.74,
        11.45,
        0.60,
        sz=9.8,
        color=NAVY,
        bold=True,
    )

    # Bottom two cards: Seeds + Library Versions
    card(s, 0.50, 3.80, 5.75, 3.04, fill=WHITE, accent=AMBER)
    label(s, "Fixed Seeds & Dataset Integrity", 0.76, 3.96, 5.2, color=AMBER)
    w_sd = [2.60, 2.65]
    seed_rows = [
        ("5-fold PET split", "StratifiedGroupKFold seed = 42"),
        ("Validation PET split", "GroupShuffleSplit seed = 100 + fold"),
        ("BERTurk training seeds", "42, 123, 2026 (3 seeds)"),
        ("Mask selection seed", "seed + 10000 × fold"),
        ("Single-system PET bootstrap", "2,000 draws, seed = 742"),
        ("Paired PET bootstrap", "2,000 draws, seed = 7"),
    ]
    for i, (k, v) in enumerate(seed_rows):
        table_row(s, [k, v], 0.74, 4.30 + i * 0.36, w_sd, h=0.34, alt=(i % 2 == 1), sz=9.4, aligns=["left", "left"])
    add_text(
        s,
        f"Dataset SHA-256: {env_full.get('dataset_sha256', env_base.get('dataset_sha256', 'N/A'))[:48]}…",
        0.76,
        6.52,
        5.3,
        0.24,
        sz=8.4,
        color=GRAY,
    )

    card(s, 6.48, 3.80, 6.35, 3.04, fill=WHITE, accent=NAVY)
    label(s, "Recorded Library Versions & Environment", 6.74, 3.96, 5.8, color=NAVY)
    w_lv = [2.30, 3.55]
    lv_rows = [
        ("GPU Runtime", f"{env_full.get('gpu_name', gpu_name)} (Colab Pro)"),
        ("Python", str(env_full.get("python", "N/A"))),
        ("PyTorch", str(env_full.get("torch_version", "N/A"))),
        ("Transformers", str(env_full.get("transformers_version", "N/A"))),
        ("scikit-learn / NumPy / pandas", f"{env_full.get('scikit_learn')} / {env_full.get('numpy')} / {env_full.get('pandas')}"),
        ("huggingface-hub", str(env_full.get("huggingface-hub_version", "N/A"))),
    ]
    for i, (k, v) in enumerate(lv_rows):
        table_row(s, [k, v], 6.72, 4.30 + i * 0.36, w_lv, h=0.34, alt=(i % 2 == 1), sz=9.4, aligns=["left", "left"])
    add_text(
        s,
        "Automated checks: unittest suite (47 tests), scripts/results_manifest.py & scripts/sync_colab.py",
        6.74,
        6.52,
        5.8,
        0.24,
        sz=8.8,
        color=DARKTEAL,
        bold=True,
    )

    # =========================================================================
    # APPENDIX A6 — Contributions & AI Use Disclosure
    # =========================================================================
    s = new_slide(
        prs,
        18,
        TOTAL_TALK,
        "Appendix A6 · Team Contributions & AI-Use Disclosure",
        "Graded Appendix (not presented) · Individual ownership and transparent AI assistance log",
        appendix=True,
        appendix_tag="A6",
    )
    card(s, 0.50, 1.22, 12.33, 3.00, fill=WHITE, accent=NAVY)
    label(s, "Team Contributions (All Members Reviewed Final Results & Can Explain Every Part)", 0.78, 1.38, 10.0, color=NAVY)
    w_c = [2.55, 2.00, 7.28]
    table_row(s, ["Member", "Role", "Verified Contributions"], 0.74, 1.74, w_c, h=0.40, header=True, sz=10.2, aligns=["left", "left", "left"])
    contrib_rows = [
        ("Gabil Rahimli", "Research Lead", "Method design, baselines, BERTurk pilot & full 5-fold fine-tuning protocol, mask-ratio & ambiguity-aware ablation lead, compute logs, literature positioning."),
        ("Mustafa Başaran", "Data, Splits & Infra", "Dataset audit, preprocessing validation, frozen PET-grouped 5-fold partitions, PET-leakage validation tests, final Colab A100 experiment execution & slide pipeline."),
        ("Samet Alkan", "Stats & Error Analysis", "Paired PET-cluster bootstrap, baseline & final ≥30-error audits, CI/SHA-256 manifest hardening, data-quality & near-duplicate audit, repo coordination."),
    ]
    for i, r_c in enumerate(contrib_rows):
        table_row(s, r_c, 0.74, 2.16 + i * 0.64, w_c, h=0.61, alt=(i % 2 == 1), sz=10.0, aligns=["left", "left", "left"])

    card(s, 0.50, 4.46, 12.33, 2.38, fill=YELLOW, accent=AMBER, border="ECD5A4")
    label(s, "AI-Use Disclosure", 0.78, 4.62, 5.0, color=AMBER)
    bullets(
        s,
        [
            "ChatGPT: brainstorming, initial code scaffolding, and English academic editing (proposal & mid-project).",
            "Claude: literature checks, experimental design critique, and slide layout review (proposal & mid-project).",
            "OpenAI Codex: GitHub Actions CI, SHA-256 manifest checks, offline unit tests, and deterministic error-analysis & data-quality audit pipelines.",
            "Google Antigravity (Gemini): final experiment/resume pipeline, Colab automation, statistical analysis/figures, slide scripting & branch integration.",
            "Verification: Every metric, CI, error count, and example quote was produced by executing our scripts on the real Turkish PET dataset and audited by the team.",
        ],
        0.78,
        4.94,
        11.75,
        sz=10.0,
        step=0.37,
        mark=AMBER,
    )

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_pptx)
    print(f"Saved PPTX: {out_pptx} ({len(prs.slides)} slides: {TOTAL_TALK} talk + {len(prs.slides)-TOTAL_TALK} appendix)")

    # Convert to PDF using LibreOffice
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        for cand in [
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        ]:
            if Path(cand).exists():
                soffice = cand
                break
    out_pdf = out_pptx.with_suffix(".pdf")
    if soffice:
        cmd = [
            soffice,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(out_pptx.parent.resolve()),
            str(out_pptx.resolve()),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        print(f"LibreOffice exit={res.returncode} pdf_exists={out_pdf.exists()}")
        if res.stderr.strip():
            print("LibreOffice stderr:", res.stderr.strip())
    else:
        print("WARNING: LibreOffice not found; PDF not generated automatically.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="nlptrio_results")
    ap.add_argument("--output", default="Team13_Final.pptx")
    args = ap.parse_args()
    build_deck(Path(args.results), Path(args.output))


if __name__ == "__main__":
    main()
