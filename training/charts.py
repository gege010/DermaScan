"""Draw the README charts from the saved results: python -m training.charts"""

from __future__ import annotations

import json

from training.data import ROOT

# GitHub shows the README on white or on near-black, so every chart has a version for each.
THEMES = {
    "": {"ink": "#191c1d", "soft": "#3f484a", "grid": "#dfe3e4", "brand": "#004f58"},
    "-dark": {"ink": "#e6edf3", "soft": "#a7b0b5", "grid": "#30363d", "brand": "#82d3e0"},
}
NAMES = {
    "akiec": "Actinic keratosis",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Common mole",
    "vasc": "Vascular lesion",
}
WIDTH, LEFT, RIGHT, TOP, ROW = 600, 178, 62, 84, 38


def text(x: float, y: float, words: str, size=15, tone="ink", anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" class="{tone}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def draw(
    colors: dict[str, str],
    title: str,
    note: str,
    rows: list[tuple[str, float, float, float]],
    bars: bool,
) -> str:
    """One row per item: a value with its range, as a bar from zero or as a dot."""
    height = TOP + ROW * len(rows) + 34
    plot = WIDTH - LEFT - RIGHT

    def at(value: float) -> float:
        return LEFT + plot * value

    bottom = TOP + ROW * len(rows)
    parts = [text(0, 26, title, 20, weight=700), text(0, 52, note, 15, "soft")]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<path d="M{at(tick):.1f} {TOP}V{bottom}" class="grid"/>')
        parts.append(text(at(tick), bottom + 20, f"{tick:.0%}", 13, "soft", "middle"))
    for i, (name, value, low, high) in enumerate(rows):
        y = TOP + ROW * (i + 0.5)
        parts.append(text(LEFT - 14, y + 5, name, anchor="end"))
        if bars:
            end = at(value)
            parts.append(
                f'<path d="M{LEFT} {y - 9:.1f}H{end - 4:.1f}q4 0 4 4v10q0 4 -4 4H{LEFT}z" '
                'class="brand"/>'
            )
            parts.append(text(end + 10, y + 5, f"{value:.0%}", weight=700))
        else:
            parts.append(
                f'<path d="M{at(low):.1f} {y:.1f}H{at(high):.1f}" class="line" '
                'stroke-width="2" stroke-linecap="round" opacity=".45"/>'
            )
            parts.append(f'<circle cx="{at(value):.1f}" cy="{y:.1f}" r="6" class="brand"/>')
            parts.append(text(WIDTH, y + 5, f"{value:.0%}", anchor="end", weight=700))
    label = "; ".join(f"{name} {value:.0%}" for name, value, _, _ in rows)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img" '
        f'aria-label="{title}. {label}" font-family="system-ui, Segoe UI, Helvetica, Arial, '
        f'sans-serif"><style>.ink{{fill:{colors["ink"]}}}.soft{{fill:{colors["soft"]}}}'
        f".brand{{fill:{colors['brand']}}}.grid{{stroke:{colors['grid']}}}"
        f".line{{stroke:{colors['brand']}}}</style>" + "".join(parts) + "</svg>\n"
    )


def save(name: str, *content, **options) -> None:
    for suffix, colors in THEMES.items():
        target = ROOT / "docs" / "images" / f"{name}{suffix}.svg"
        target.write_text(draw(colors, *content, **options), "utf-8")


def main() -> None:
    report = json.loads((ROOT / "content" / "model-report.json").read_text("utf-8"))["current"]
    leak = json.loads((ROOT / "training" / "results" / "leakage.json").read_text("utf-8"))
    recalls = sorted(report["classes"], key=lambda c: -c["recall"])
    save(
        "recall",
        "Share of each lesion type recognised",
        f"{report['test_images']:,} official test photos. Lines are 95% intervals.",
        [(NAMES[c["code"]], c["recall"], *c["ci95"]) for c in recalls],
        bars=False,
    )
    scores = leak["models"]["logistic_regression"]
    labels = {
        "random": "Random photo split",
        "by_lesion": "Split by lesion",
        "new_lesions": "Official test set",
    }
    save(
        "leakage",
        "The same classifier, scored three ways",
        f"Balanced accuracy, mean of {leak['repeats']} runs.",
        [(labels[k], scores[k]["balanced_accuracy"]["mean"], 0, 0) for k in labels],
        bars=True,
    )


if __name__ == "__main__":
    main()
