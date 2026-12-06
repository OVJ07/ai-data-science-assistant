"""
scripts/download_datasets.py
────────────────────────────
Downloads the three sample benchmark datasets (Titanic, Adult Census,
Bank Marketing) into ``datasets/`` using scikit-learn's OpenML loader.

``datasets/`` is gitignored to keep the repository lightweight; run this
script once after cloning if you want to reproduce the benchmark runs
or test the Streamlit app with these public datasets.
"""

from pathlib import Path
from sklearn.datasets import fetch_openml


DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def download_titanic(out_dir: Path) -> Path:
    dest = out_dir / "titanic.csv"
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return dest
    print("Fetching Titanic (OpenML data_id=40945)...")
    bunch = fetch_openml(data_id=40945, as_frame=True, parser="auto")
    df = bunch.frame
    df.to_csv(dest, index=False)
    print(f"[ok] Saved {dest} ({len(df)} rows)")
    return dest


def download_adult(out_dir: Path) -> Path:
    dest = out_dir / "adult.csv"
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return dest
    print("Fetching Adult Census (OpenML data_id=1590)...")
    bunch = fetch_openml(data_id=1590, as_frame=True, parser="auto")
    df = bunch.frame
    if "class" in df.columns and "income" not in df.columns:
        df = df.rename(columns={"class": "income"})
    df.to_csv(dest, index=False)
    print(f"[ok] Saved {dest} ({len(df)} rows)")
    return dest


def download_bank_marketing(out_dir: Path) -> Path:
    dest = out_dir / "marketing-data.csv"
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return dest
    print("Fetching Bank Marketing (OpenML data_id=1461)...")
    bunch = fetch_openml(data_id=1461, as_frame=True, parser="auto")
    df = bunch.frame
    if "Class" in df.columns and "is_success" not in df.columns:
        df["is_success"] = df["Class"].map({"1": "no", "2": "yes", 1: "no", 2: "yes"}).fillna(df["Class"])
        df = df.drop(columns=["Class"])
    df.to_csv(dest, index=False)
    print(f"[ok] Saved {dest} ({len(df)} rows)")
    return dest


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    download_titanic(DATASETS_DIR)
    download_adult(DATASETS_DIR)
    download_bank_marketing(DATASETS_DIR)


if __name__ == "__main__":
    main()
