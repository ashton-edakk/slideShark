"""
Hardcoded SSIM
"""

from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

#Hardcoded paths -- WILL CHAENGE
ROOT = Path(__file__).resolve().parent
DECK_DIR = ROOT / "data" / "decks" / "sample_deck"
QUERY_PATHS = [
    ROOT / "data" / "queries" / "query_ex.png",
    ROOT / "data" / "queries" / "query_ex2.png",
    ROOT / "results" / "detection" / "CS415L7Slide30_60deg_b_flat.jpg", 
]


#this is to account for multiple image formarts 
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# standardized size
COMPARE_SIZE = (512, 512)
TOP_K = 5


#load gayscale image
def load_grayscale(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"  [warn] could not read image: {path}")
        return None
    return image

#grab all images from deck -- WILL HAVE IMAGE CHECK ALL DECKS LATER ON
def list_deck_images(deck_dir: Path) -> list[Path]:
    if not deck_dir.is_dir():
        raise FileNotFoundError(f"Deck folder not found: {deck_dir}")
    paths = sorted(
        p for p in deck_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(
            f"No slide images found in {deck_dir}. "
            f"Add PNG/JPG files and try again."
        )
    return paths

#prime for SSSM by resizing to a standard size for comparison
def prepare_for_ssim(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, COMPARE_SIZE, interpolation=cv2.INTER_AREA)


#score query against deck and return a list of tuples containing the slide path and its corresponding SSIM score
def score_query_against_deck(
    query: np.ndarray, deck_paths: list[Path]
) -> list[tuple[Path, float]]:
    query_resized = prepare_for_ssim(query)
    scores: list[tuple[Path, float]] = []

    for slide_path in deck_paths:
        slide = load_grayscale(slide_path)
        if slide is None:
            continue
        slide_resized = prepare_for_ssim(slide)
        score = float(ssim(query_resized, slide_resized))
        scores.append((slide_path, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def main() -> None:
    print(f"Deck: {DECK_DIR}")
    deck_paths = list_deck_images(DECK_DIR)
    print(f"Loaded {len(deck_paths)} slide(s)\n")

    existing_queries = [p for p in QUERY_PATHS if p.is_file()]
    missing_queries = [p for p in QUERY_PATHS if not p.is_file()]

    for path in missing_queries:
        print(f"[skip] query not found: {path}")

    if not existing_queries:
        raise FileNotFoundError(
            "No query images found. Place files under data/queries/ "
            "and update QUERY_PATHS in match_ssim.py if needed."
        )

    for query_path in existing_queries:
        print("=" * 60)
        print(f"Query: {query_path.name}")
        query = load_grayscale(query_path)
        if query is None:
            continue

        scores = score_query_against_deck(query, deck_paths)
        if not scores:
            print("  No comparable slides (all failed to load).")
            continue

        print(f"  Top {min(TOP_K, len(scores))} matches:")
        for rank, (slide_path, score) in enumerate(scores[:TOP_K], start=1):
            print(f"    {rank}. {slide_path.name}: SSIM={score:.4f}")

        best_path, best_score = scores[0]
        print(f"  BEST: {best_path.name} (SSIM={best_score:.4f})")


if __name__ == "__main__":
    main()
