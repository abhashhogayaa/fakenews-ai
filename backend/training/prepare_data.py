"""Convert LIAR / ISOT / FakeNewsNet / generic CSV into train.csv, val.csv, test.csv with columns: text,label (1=fake).

  python -m training.prepare_data --format liar --src datasets/raw/liar --out datasets/text
  python -m training.prepare_data --format isot --src datasets/raw/isot --out datasets/text
  python -m training.prepare_data --format fakenewsnet --src datasets/raw/fnn --out datasets/text
  python -m training.prepare_data --format csv --src my.csv --text-col body --label-col y --fake-values fake,1 --out datasets/text
"""
import argparse
import re
from pathlib import Path

import pandas as pd

LIAR_FAKE = {"pants-fire", "false", "barely-true"}  # binarisation is a design choice; see README


def split(df: pd.DataFrame, out: Path, seed: int = 42) -> None:
    df = df.dropna().drop_duplicates("text").sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(df)
    parts = {"train": df[: int(.8 * n)], "val": df[int(.8 * n): int(.9 * n)], "test": df[int(.9 * n):]}
    out.mkdir(parents=True, exist_ok=True)
    for k, v in parts.items():
        v.to_csv(out / f"{k}.csv", index=False)
        print(f"{k}: {len(v)} rows, fake ratio {v.label.mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=["liar", "isot", "fakenewsnet", "csv"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="datasets/text")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--fake-values", default="fake,1")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)

    if a.format == "liar":  # official TSVs have no header: col1=label, col2=statement; keep official splits
        out.mkdir(parents=True, exist_ok=True)
        for name, o in (("train", "train"), ("valid", "val"), ("test", "test")):
            df = pd.read_csv(src / f"{name}.tsv", sep="\t", header=None, usecols=[1, 2], names=["l", "text"])
            df["label"] = df.l.isin(LIAR_FAKE).astype(int)
            df[["text", "label"]].dropna().to_csv(out / f"{o}.csv", index=False)
            print(o, len(df), "rows")
        return
    if a.format == "isot":  # Fake.csv / True.csv with title,text
        f, t = pd.read_csv(src / "Fake.csv"), pd.read_csv(src / "True.csv")
        # Strip the agency tag that trivially leaks the label ("WASHINGTON (Reuters) - ")
        t["text"] = t["text"].str.replace(r"^.{0,60}?\(Reuters\)\s*-\s*", "", regex=True)
        df = pd.concat([f.assign(label=1), t.assign(label=0)])
        df["text"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.strip()
        return split(df[["text", "label"]], out)
    if a.format == "fakenewsnet":  # CSVs such as politifact_fake.csv / gossipcop_real.csv with a 'title' column
        frames = []
        for p in src.glob("*_*.csv"):
            d = pd.read_csv(p)
            frames.append(pd.DataFrame({"text": d["title"], "label": int("fake" in p.stem)}))
        return split(pd.concat(frames), out)
    df = pd.read_csv(src)
    fake = {v.strip().lower() for v in a.fake_values.split(",")}
    df = pd.DataFrame({"text": df[a.text_col], "label": df[a.label_col].astype(str).str.lower().isin(fake).astype(int)})
    split(df, out)


if __name__ == "__main__":
    main()
