#!/usr/bin/env python
"""
presubmission_audit.py
======================

Single gate for the Part A manuscript. Runs every remaining pre-submission
check and exits nonzero if any BLOCKER is outstanding.

Checks, in order:

  1  Figure and table callouts   every caption has an in-text citation
  2  Placeholder graphics        embedded images too small or too plain to be
                                 the real figure (the Figures 5-8 problem)
  3  Drafting notes and stubs    [[PORT]] / [[TODO]] / [[STUB]], TBD, XXX,
                                 acknowledgment placeholders, and the trailing
                                 drafting note
  4  Stale figure language       "left panel" / "right panel" references that
                                 no longer match the current Figure 3
  5  Metric ambiguity            a value printed in Table 1 as raw RMSE that
                                 also appears in the text as a bias-free value
                                 without being labelled
  6  Em-dash rule                zero em-dashes; range and compound-name
                                 en-dashes are allowed
  7  Table 1 numbers             delegated to verify_table1.py when --reports
                                 is supplied

Usage:
    python presubmission_audit.py --docx Mesonet_paperA_COMPLETEv4.docx
    python presubmission_audit.py --docx out.docx --reports outputs/reports --year 2024

Severity: BLOCKER fails the run; WARN is reported but does not fail.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import subprocess
import sys
import zipfile

BLOCKER, WARN, OK = "BLOCKER", "WARN", "OK"

# Values printed in Table 1 as RAW RMSE. If one of these appears in body text
# in a bias-free context without the words "bias-free" nearby, it is ambiguous.
TABLE1_RAW = ["6.022", "5.865", "0.759", "0.690", "0.727", "0.675",
              "0.931", "0.936", "0.394", "0.407", "0.905", "0.924",
              "48.71", "49.10"]

STUB_PATTERNS = [
    (r"\[\[\s*(PORT|TODO|STUB|FIXME)[^\]]*\]\]", "bracketed stub marker"),
    (r"\bTBD\b", "TBD"),
    (r"\bXXX+\b", "XXX"),
    (r"\[insert[^\]]{0,60}\]", "bracketed insert"),
    (r"placeholder", "the word 'placeholder'"),
    (r"\bLorem ipsum\b", "lorem ipsum"),
    (r"acknowledg(?:e)?ments?[^.]{0,40}(?:TBD|to be|pending|placeholder)",
     "acknowledgment placeholder"),
]

STALE_PATTERNS = [
    (r"(left|right)\s+panel", "panel-position language"),
    (r"six-bin|6-bin", "six-bin reference"),
    (r"nothing further for", "drafting-note phrasing"),
]


class Report:
    def __init__(self):
        self.items = []

    def add(self, severity, check, detail):
        self.items.append((severity, check, detail))

    def blockers(self):
        return [i for i in self.items if i[0] == BLOCKER]

    def dump(self):
        width = max((len(i[1]) for i in self.items), default=10)
        current = None
        for sev, check, detail in self.items:
            if check != current:
                print()
                current = check
            print(f"  {sev:8s} {check:{width}s}  {detail}")


# ------------------------------------------------------------------ docx text
def docx_parts(path):
    with zipfile.ZipFile(path) as z:
        doc = z.read("word/document.xml").decode("utf-8")
        media = {}
        for n in z.namelist():
            if n.startswith("word/media/") and os.path.basename(n):
                media[os.path.basename(n)] = z.read(n)
        try:
            rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
        except KeyError:
            rels = ""
    return doc, media, rels


def plain_text(document_xml):
    """Strip tags, inserting a space where paragraphs and runs meet."""
    t = re.sub(r"</w:p>", "\n", document_xml)
    t = re.sub(r"<[^>]+>", "", t)
    t = t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    t = t.replace("\u00a0", " ")
    return t


# --------------------------------------------------------------------- checks
def check_callouts(text, rep):
    captions = sorted(set(int(m.group(2)) for m in
                          re.finditer(r"\b(Figure|Table)\s+(\d+)\.\s", text)
                          if m.group(1)))
    for kind in ("Figure", "Table"):
        nums = sorted(set(int(m.group(1)) for m in
                          re.finditer(rf"\b{kind}\s+(\d+)\.\s", text)))
        for n in nums:
            # a callout is any mention NOT immediately followed by ". " caption form
            body = re.findall(rf"\b(?:{kind}|{kind[:3]}\.)\s+{n}\b(?!\.\s)", text)
            if not body:
                rep.add(BLOCKER, "callouts",
                        f"{kind} {n} has a caption but no in-text citation")
            else:
                rep.add(OK, "callouts", f"{kind} {n} cited {len(body)}x in text")
    if not captions:
        rep.add(WARN, "callouts", "no captions detected; check the regex")


def check_placeholders(media, rep, min_bytes, min_px):
    try:
        from PIL import Image
        have_pil = True
    except Exception:
        have_pil = False
        rep.add(WARN, "graphics", "PIL not installed; size-only heuristic")

    for name in sorted(media):
        blob = media[name]
        if name.lower().endswith((".emf", ".wmf", ".svg", ".eps", ".pdf")):
            kb = len(blob) // 1024
            sev, note = (BLOCKER, "suspiciously small for a vector figure") \
                if kb < 20 else (OK, "vector figure")
            rep.add(sev, "graphics", f"{name} {kb} KB, {note}")
            continue
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            rep.add(WARN, "graphics", f"{name} unrecognised type, not checked")
            continue
        flags = []
        if len(blob) < min_bytes:
            flags.append(f"only {len(blob)//1024} KB")
        if have_pil:
            try:
                im = Image.open(io.BytesIO(blob))
                w, h = im.size
                if min(w, h) < min_px:
                    flags.append(f"{w}x{h} px")
                cols = im.convert("RGB").getcolors(maxcolors=256)
                if cols is not None and len(cols) <= 8:
                    flags.append(f"only {len(cols)} distinct colours")
            except Exception as exc:
                flags.append(f"unreadable ({exc})")
        if flags:
            rep.add(BLOCKER, "graphics",
                    f"{name} looks like a placeholder: {', '.join(flags)}")
        else:
            rep.add(OK, "graphics", f"{name} {len(blob)//1024} KB, looks real")


def check_stubs(text, rep):
    hits = 0
    for pat, label in STUB_PATTERNS:
        for m in re.finditer(pat, text, re.I):
            hits += 1
            ctx = text[max(0, m.start() - 60):m.end() + 60].replace("\n", " ")
            rep.add(BLOCKER, "stubs", f"{label}: ...{ctx.strip()}...")
    if not hits:
        rep.add(OK, "stubs", "no stub markers or placeholders found")


def check_stale(text, rep):
    hits = 0
    for pat, label in STALE_PATTERNS:
        for m in re.finditer(pat, text, re.I):
            hits += 1
            ctx = text[max(0, m.start() - 90):m.end() + 90].replace("\n", " ")
            rep.add(WARN, "stale-language", f"{label}: ...{ctx.strip()}...")
    if not hits:
        rep.add(OK, "stale-language", "no panel-position or six-bin language")


PROSE_CUES = ("rmse", "score", "tie", "falls", "improves", "versus",
              "degrades", "gain", "loss")


def check_metric_ambiguity(text, rep):
    """Flag a Table 1 raw value reused in PROSE without a metric label.

    Table rows are dense with decimals; prose is not. Requiring a low decimal
    density plus a prose cue word keeps the check off the tables themselves.
    """
    flagged = 0
    for val in TABLE1_RAW:
        for m in re.finditer(re.escape(val), text):
            window = text[max(0, m.start() - 200):m.end() + 200]
            low = window.lower()
            if len(re.findall(r"\d+\.\d+", window)) >= 4:
                continue                      # table row, not prose
            if not any(c in low for c in PROSE_CUES):
                continue
            if "bias-free" in low or "bias free" in low or "raw rmse" in low:
                continue                      # already labelled
            ctx = text[max(0, m.start() - 100):m.end() + 100].replace("\n", " ")
            rep.add(WARN, "metric-labels",
                    f"{val} used in prose without a metric label: "
                    f"...{ctx.strip()}...")
            flagged += 1
    if not flagged:
        rep.add(OK, "metric-labels",
                "every Table 1 value reused in text is labelled")


def check_dashes(text, rep):
    em = text.count("\u2014")
    if em:
        for m in list(re.finditer("\u2014", text))[:10]:
            ctx = text[max(0, m.start() - 60):m.end() + 60].replace("\n", " ")
            rep.add(BLOCKER, "em-dash", f"...{ctx.strip()}...")
        if em > 10:
            rep.add(BLOCKER, "em-dash", f"...and {em - 10} more")
    else:
        rep.add(OK, "em-dash", "zero em-dashes")
    rep.add(OK, "em-dash", f"en-dashes present: {text.count(chr(0x2013))} (allowed)")


def check_table1(reports, year, script, rep):
    if not reports:
        rep.add(WARN, "table-1", "no --reports given; numeric check skipped")
        return
    if not os.path.exists(script):
        rep.add(WARN, "table-1", f"{script} not found; numeric check skipped")
        return
    cmd = [sys.executable, script, "--reports", reports, "--year", str(year)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    tail = proc.stdout.strip().splitlines()
    for line in tail:
        if "MISS" in line or line.startswith("RESULT") or "manuscript:" in line:
            rep.add(BLOCKER if "MISS" in line else OK, "table-1", line.strip())
    if proc.returncode == 0 and not any("MISS" in l for l in tail):
        rep.add(OK, "table-1", "all Table 1 cells reproduce from the parquets")
    if proc.stderr.strip():
        rep.add(WARN, "table-1", proc.stderr.strip().splitlines()[-1])


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--reports", default=None,
                    help="outputs/reports, to enable the Table 1 numeric check")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--verify-script", default="verify_table1.py")
    ap.add_argument("--min-image-kb", type=int, default=40)
    ap.add_argument("--min-image-px", type=int, default=400)
    ap.add_argument("--show-ok", action="store_true",
                    help="print passing checks too")
    args = ap.parse_args()

    doc, media, _ = docx_parts(args.docx)
    text = plain_text(doc)

    rep = Report()
    check_callouts(text, rep)
    check_placeholders(media, rep, args.min_image_kb * 1024, args.min_image_px)
    check_stubs(text, rep)
    check_stale(text, rep)
    check_metric_ambiguity(text, rep)
    check_dashes(text, rep)
    check_table1(args.reports, args.year, args.verify_script, rep)

    print("=" * 78)
    print(f"PRE-SUBMISSION AUDIT  {os.path.basename(args.docx)}")
    print("=" * 78)

    shown = Report()
    shown.items = [i for i in rep.items if args.show_ok or i[0] != OK]
    if shown.items:
        shown.dump()
    else:
        print("\n  everything passed")

    nb = len(rep.blockers())
    nw = len([i for i in rep.items if i[0] == WARN])
    print()
    print("=" * 78)
    print(f"RESULT: {nb} blocker(s), {nw} warning(s)")
    if nb == 0:
        print("No blockers. Review the warnings, then submit.")
    return 1 if nb else 0


if __name__ == "__main__":
    sys.exit(main())
