"""Draw the README charts from the saved results: python -m training.charts"""

from __future__ import annotations

import json

from training.data import ROOT

INK, SOFT, GRID, BRAND = "#191c1d", "#3f484a", "#dfe3e4", "#004f58"
NAMES = {
    "akiec": "Actinic keratosis",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Common mole",
    "vasc": "Vascular lesion",
}
WIDTH, LEFT, RIGHT, TOP, ROW = 760, 250, 70, 84, 38


def text(x: float, y: float, words: str, size=14, fill=INK, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def chart(title: str, note: str, rows: list[tuple[str, float, float, float]], bars: bool) -> str:
    """One row per item: a value with its range, as a bar from zero or as a dot."""
    height = TOP + ROW * len(rows) + 34
    plot = WIDTH - LEFT - RIGHT

    def at(value: float) -> float:
        return LEFT + plot * value

    bottom = TOP + ROW * len(rows)
    parts = [text(20, 32, title, 18, weight=700), text(20, 54, note, 13, SOFT)]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<path d="M{at(tick):.1f} {TOP}V{bottom}" stroke="{GRID}"/>')
        parts.append(text(at(tick), bottom + 20, f"{tick:.0%}", 12, SOFT, "middle"))
    for i, (name, value, low, high) in enumerate(rows):
        y = TOP + ROW * (i + 0.5)
        parts.append(text(LEFT - 14, y + 5, name, anchor="end"))
        if bars:
            end = at(value)
            parts.append(
                f'<path d="M{LEFT} {y - 9:.1f}H{end - 4:.1f}q4 0 4 4v10q0 4 -4 4H{LEFT}z" '
                f'fill="{BRAND}"/>'
            )
            parts.append(text(end + 10, y + 5, f"{value:.0%}", weight=700))
        else:
            parts.append(
                f'<path d="M{at(low):.1f} {y:.1f}H{at(high):.1f}" stroke="{BRAND}" '
                'stroke-width="2" stroke-linecap="round" opacity=".45"/>'
            )
            parts.append(f'<circle cx="{at(value):.1f}" cy="{y:.1f}" r="5.5" fill="{BRAND}"/>')
            parts.append(text(WIDTH - 20, y + 5, f"{value:.0%}", anchor="end", weight=700))
    label = "; ".join(f"{name} {value:.0%}" for name, value, _, _ in rows)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img" '
        f'aria-label="{title}. {label}" font-family="system-ui, Segoe UI, Helvetica, Arial, '
        f'sans-serif"><rect width="{WIDTH}" height="{height}" rx="16" fill="#fff"/>'
        + "".join(parts)
        + "</svg>\n"
    )


def main() -> None:
    report = json.loads((ROOT / "content" / "model-report.json").read_text("utf-8"))["current"]
    leak = json.loads((ROOT / "training" / "results" / "leakage.json").read_text("utf-8"))
    folder = ROOT / "docs" / "images"
    recalls = sorted(report["classes"], key=lambda c: -c["recall"])
    (folder / "recall.svg").write_text(
        chart(
            "Share of each lesion type recognised",
            f"{report['test_images']:,} official test photos. Lines are 95% intervals.",
            [(NAMES[c["code"]], c["recall"], *c["ci95"]) for c in recalls],
            bars=False,
        ),
        "utf-8",
    )
    scores = leak["models"]["logistic_regression"]
    labels = {
        "random": "Random photo split",
        "by_lesion": "Split by lesion",
        "new_lesions": "Official test, new lesions",
    }
    (folder / "leakage.svg").write_text(
        chart(
            "The same classifier, scored three ways",
            f"Balanced accuracy, mean of {leak['repeats']} runs.",
            [(labels[k], scores[k]["balanced_accuracy"]["mean"], 0, 0) for k in labels],
            bars=True,
        ),
        "utf-8",
    )


if __name__ == "__main__":
    main()
