"""Phase 6 automated manuscript number & structure audit.

Cross-verifies every metric referenced via provenance markers in manuscript/main.tex
against results/metrics/*.json, checks abstract word count (<=150 words), main text
word count (<=3,500 words), absence of 'available upon request', and figure refs.
Exits non-zero on any mismatch.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = ROOT / "manuscript" / "main.tex"
METRICS_DIR = ROOT / "results" / "metrics"


def _strip_latex(text: str) -> str:
    t = re.sub(r"%.*", "", text)
    t = re.sub(r"\\cite\{[^}]*\}", "", t)
    t = re.sub(r"\\ref\{[^}]*\}", "1", t)
    t = re.sub(r"\\label\{[^}]*\}", "", t)
    t = re.sub(r"\\begin\{[^}]*\}.*?\\end\{[^}]*\}", " ", t, flags=re.S)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[{}~$^_\\]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _resolve_json_path(file_name: str, dotted_key: str) -> float:
    data = json.loads((METRICS_DIR / file_name).read_text(encoding="utf-8"))
    cur = data
    for tok in dotted_key.split("."):
        if isinstance(cur, list):
            cur = cur[int(tok)]
        else:
            cur = cur[tok]
    return float(cur)


def main() -> None:
    if not TEX_PATH.exists():
        print(f"ERROR: Missing {TEX_PATH}")
        sys.exit(1)
    tex = TEX_PATH.read_text(encoding="utf-8")

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Abstract word count <= 150
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    if not m_abs:
        errors.append("Missing abstract environment")
        abs_words = 0
    else:
        abs_text = _strip_latex(m_abs.group(1))
        abs_words = len(abs_text.split())
        if abs_words > 150:
            errors.append(f"Abstract exceeds 150 words: {abs_words}")

    # 2. Main text word count (Introduction + Results + Discussion) <= 3500
    m_main = re.search(r"\\section\{Introduction\}(.*?)\\section\{Methods\}", tex, flags=re.S)
    main_words = len(_strip_latex(m_main.group(1)).split()) if m_main else 0
    if main_words > 3500:
        errors.append(f"Main text exceeds 3500 words: {main_words}")

    # 3. Forbid 'available upon request'
    if "available upon request" in tex.lower():
        errors.append("Forbidden phrase 'available upon request' found in manuscript")

    # 4. Verify all \includegraphics files exist
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for fig in figs:
        fp = (TEX_PATH.parent / fig).resolve()
        if not fp.exists():
            errors.append(f"Missing figure file referenced by LaTeX: {fig} ({fp})")

    # 5. Verify provenance-tagged numbers: % PROV: file.json::key.path == value (tol=...)
    prov_pattern = re.compile(r"%\s*PROV:\s*([^:\s]+)::([^\s]+)\s*==\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(?:tol=([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?))?")
    prov_checks = 0
    for m in prov_pattern.finditer(tex):
        fname, keypath, val_s, tol_s = m.groups()
        expected = float(val_s)
        tol = float(tol_s) if tol_s else 0.005
        actual = _resolve_json_path(fname, keypath)
        prov_checks += 1
        if abs(actual - expected) > tol:
            errors.append(f"Number mismatch for {fname}::{keypath}: tex={expected}, artifact={actual:.6f} (tol={tol})")

    # 6. Check required sections
    for sec in ("Introduction", "Results", "Discussion", "Methods", "Data Availability", "Code Availability"):
        if f"\\section{{{sec}}}" not in tex:
            errors.append(f"Missing required section: {sec}")

    # 7. Check all \cite keys exist in references.bib
    bib_path = TEX_PATH.parent / "references.bib"
    if bib_path.exists():
        bib_txt = bib_path.read_text(encoding="utf-8")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
        cited = set()
        for cg in re.findall(r"\\cite\{([^}]+)\}", tex):
            for k in cg.split(","):
                cited.add(k.strip())
        missing_bib = sorted(cited - bib_keys)
        if missing_bib:
            errors.append(f"Unresolved citations not in references.bib: {missing_bib}")
    else:
        warnings.append("references.bib not found")

    # 8. Check inline macro values generated from JSON
    macro_path = TEX_PATH.parent / "generated_metrics.tex"
    if not macro_path.exists():
        warnings.append("generated_metrics.tex not found")

    summary = {
        "abstract_word_count": abs_words,
        "main_text_word_count": main_words,
        "figures_verified": len(figs),
        "provenance_checks": prov_checks,
        "errors": errors,
        "warnings": warnings,
        "status": "PASS" if not errors else "FAIL",
    }
    (METRICS_DIR / "phase6_manuscript_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
