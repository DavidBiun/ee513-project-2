"""Writing results: LaTeX escaping, number and exposure formatting, and results.json merging."""

import json


def tex_escape(text):
    return (str(text).replace("\\", "\\textbackslash{}")
                     .replace("_", "\\_")
                     .replace("%", "\\%")
                     .replace("&", "\\&")
                     .replace("#", "\\#"))


def fmt(value, digits=2):
    return f"{value:.{digits}f}"


def pm(value, se, digits):
    """value $\\pm$ se for LaTeX, both to the same number of decimals."""
    return f"{value:.{digits}f} $\\pm$ {se:.{digits}f}"


def fmt_exposure(num, den):
    """An exposure fraction as a photographer writes it: 1/250 s, 2 s."""
    seconds = num / den
    if seconds >= 0.5:
        text = f"{seconds:.0f}" if abs(seconds - round(seconds)) < 0.05 else f"{seconds:.2f}"
        return text + " s"
    inv = den / num
    if abs(inv - round(inv)) < 0.05:
        return f"1/{round(inv)} s"
    return f"1/{inv:.1f} s"


def fmt_fnumber(fnum):
    if abs(fnum - round(fnum)) < 0.05:
        return f"f/{round(fnum):.0f}"
    return f"f/{fnum:.1f}"


def merge_results_json(path, payload):
    """Update a JSON results file in place, keeping keys other scripts wrote."""
    existing = {}
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
    existing.update(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
