import argparse
import csv
import re
import shutil
from pathlib import Path

TARGET_CLASSES = ["Acne", "Eczema", "Psoriasis", "Melanoma", "Normal"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

FOLDER_KEYWORDS = {
    "Acne": ["acne", "pimple", "pimples", "blackhead", "whitehead", "rosacea"],
    "Eczema": ["eczema", "dermatitis", "atopic"],
    "Psoriasis": ["psoriasis"],
    "Melanoma": ["melanoma", "melanocytic", "skin_cancer_melanoma"],
    "Normal": ["normal", "healthy", "clear_skin", "no_disease"],
}

HAM_DX_TO_TARGET = {
    "mel": "Melanoma",
    "akiec": "Normal",
    "bcc": "Normal",
    "bkl": "Normal",
    "df": "Normal",
    "nv": "Normal",
    "vasc": "Normal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare skin disease dataset folders.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    folders_parser = subparsers.add_parser(
        "from-folders",
        help="Copy images from any labeled folder structure using keyword matching.",
    )
    folders_parser.add_argument("--source_dir", required=True, type=str)
    folders_parser.add_argument("--target_dir", type=str, default="../dataset")
    folders_parser.add_argument(
        "--max_images",
        type=int,
        default=0,
        help="Maximum images to copy (0 = no limit).",
    )

    ham_parser = subparsers.add_parser(
        "from-ham10000",
        help="Prepare dataset from HAM10000 metadata + images directory.",
    )
    ham_parser.add_argument("--metadata_csv", required=True, type=str)
    ham_parser.add_argument("--images_dir", required=True, type=str)
    ham_parser.add_argument("--target_dir", type=str, default="../dataset")
    ham_parser.add_argument(
        "--max_images",
        type=int,
        default=0,
        help="Maximum images to copy (0 = no limit).",
    )

    return parser.parse_args()


def ensure_target_dirs(target_dir: Path) -> None:
    for class_name in TARGET_CLASSES:
        (target_dir / class_name).mkdir(parents=True, exist_ok=True)


def is_image(file_path: Path) -> bool:
    return file_path.suffix.lower() in IMAGE_EXTENSIONS


def unique_target_path(target_dir: Path, class_name: str, src: Path) -> Path:
    target = target_dir / class_name / src.name
    if not target.exists():
        return target

    index = 1
    while True:
        candidate = target_dir / class_name / f"{src.stem}_{index}{src.suffix.lower()}"
        if not candidate.exists():
            return candidate
        index += 1


def copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def detect_label_by_keywords(file_path: Path) -> str | None:
    text = str(file_path).lower().replace("\\", "/")
    file_name = file_path.name.lower()

    # Special handling for mixed folder: "Melanoma Skin Cancer Nevi and Moles"
    # Use filename terms to separate likely melanoma vs benign nevi/moles.
    if "melanoma skin cancer nevi and moles" in text:
        if re.search(r"melanoma", file_name):
            return "Melanoma"
        if re.search(r"nevi|nevus|mole|moles", file_name):
            return "Normal"
        return "Melanoma"

    matched = []
    for label, keywords in FOLDER_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            matched.append(label)
    if len(matched) == 1:
        return matched[0]
    return None


def print_summary(copied_counts: dict[str, int], skipped: int, target_dir: Path) -> None:
    print("\nDataset preparation complete.")
    print(f"Target directory: {target_dir}")
    for class_name in TARGET_CLASSES:
        print(f"- {class_name}: {copied_counts.get(class_name, 0)} copied")
    print(f"- Skipped/unmapped: {skipped}")

    missing = [class_name for class_name in TARGET_CLASSES if copied_counts.get(class_name, 0) == 0]
    if missing:
        print("\nWarning: These classes still have 0 images:")
        print(", ".join(missing))
        print("Add images for them before training with all 5 classes.")


def prepare_from_folders(source_dir: Path, target_dir: Path, max_images: int) -> None:
    ensure_target_dirs(target_dir)
    copied_counts = {class_name: 0 for class_name in TARGET_CLASSES}
    skipped = 0
    copied_total = 0

    for file_path in source_dir.rglob("*"):
        if not file_path.is_file() or not is_image(file_path):
            continue

        label = detect_label_by_keywords(file_path)
        if label is None:
            skipped += 1
            continue

        dest = unique_target_path(target_dir, label, file_path)
        copy_file(file_path, dest)
        copied_counts[label] += 1
        copied_total += 1

        if max_images > 0 and copied_total >= max_images:
            break

    print_summary(copied_counts, skipped, target_dir)


def build_image_index(images_dir: Path) -> dict[str, Path]:
    index = {}
    for file_path in images_dir.rglob("*"):
        if file_path.is_file() and is_image(file_path):
            index[file_path.stem] = file_path
    return index


def prepare_from_ham(metadata_csv: Path, images_dir: Path, target_dir: Path, max_images: int) -> None:
    ensure_target_dirs(target_dir)
    image_index = build_image_index(images_dir)
    copied_counts = {class_name: 0 for class_name in TARGET_CLASSES}
    skipped = 0
    copied_total = 0

    with metadata_csv.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"image_id", "dx"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(
                f"Metadata must contain columns {required}. Found: {reader.fieldnames}"
            )

        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            dx = (row.get("dx") or "").strip().lower()
            if not image_id or dx not in HAM_DX_TO_TARGET:
                skipped += 1
                continue

            src = image_index.get(image_id)
            if src is None:
                skipped += 1
                continue

            label = HAM_DX_TO_TARGET[dx]
            dest = unique_target_path(target_dir, label, src)
            copy_file(src, dest)
            copied_counts[label] += 1
            copied_total += 1

            if max_images > 0 and copied_total >= max_images:
                break

    print_summary(copied_counts, skipped, target_dir)
    print(
        "\nNote: HAM10000 natively maps strongly to Melanoma/Normal for this 5-class setup."
    )
    print("For Acne/Eczema/Psoriasis, add images from an additional dataset.")


def main() -> None:
    args = parse_args()

    if args.mode == "from-folders":
        source_dir = Path(args.source_dir).resolve()
        target_dir = Path(args.target_dir).resolve()
        if not source_dir.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        prepare_from_folders(source_dir, target_dir, args.max_images)
        return

    if args.mode == "from-ham10000":
        metadata_csv = Path(args.metadata_csv).resolve()
        images_dir = Path(args.images_dir).resolve()
        target_dir = Path(args.target_dir).resolve()
        if not metadata_csv.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
        if not images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        prepare_from_ham(metadata_csv, images_dir, target_dir, args.max_images)
        return

    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
