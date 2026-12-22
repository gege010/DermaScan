"""Dataset label names and the labels that always call for an in-person check."""

DISPLAY_NAMES = {
    "acne": "Jerawat",
    "dry": "Kulit kering",
    "oily": "Kulit berminyak",
    "normal": "Kulit tanpa kelainan menurut dataset",
    "combination": "Kulit kombinasi",
    "hyperpigmentation": "Hiperpigmentasi",
    "Nail_psoriasis": "Psoriasis kuku",
    "SJS-TEN": "Reaksi obat berat (SJS/TEN)",
    "Vitiligo": "Vitiligo",
    "akiec": "Keratosis aktinik",
    "bcc": "Karsinoma sel basal",
    "bkl": "Keratosis jinak",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Tahi lalat biasa (nevus)",
    "vasc": "Lesi pembuluh darah",
}
REVIEW_CLASSES = {"mel", "bcc", "akiec", "SJS-TEN"}
# The model misses about two in three melanomas as its first guess, so a review
# label only needs a small share of the score to raise the recommendation.
REVIEW_SCORE = 0.10


def needs_review(candidates: list[dict]) -> bool:
    return any(
        item["code"] in REVIEW_CLASSES and (index == 0 or item["score"] >= REVIEW_SCORE)
        for index, item in enumerate(candidates)
    )
