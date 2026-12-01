from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener


def main():
    register_heif_opener()
    photos_dir = Path(__file__).resolve().parent / "data" / "test_photos"
    heic_files = [
        path for path in photos_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".heic"
    ]

    if not heic_files:
        print(f"No HEIC files found in {photos_dir}")
        return

    for source in heic_files:
        destination = source.with_suffix(".png")
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGB")
            image.save(destination, "PNG")
        print(f"Converted {source.name} -> {destination.name}")


if __name__ == "__main__":
    main()