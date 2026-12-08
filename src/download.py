"""Download every Premier League season (2000/01 - 2025/26) from football-data.co.uk."""
import csv
import io
import pathlib
import tempfile
import os
import requests


def save_download(path, content):
    """Replace a cached season only after the complete new file is written."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = pathlib.Path(handle.name)
            handle.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    out = pathlib.Path("data/raw/fd")
    out.mkdir(parents=True, exist_ok=True)
    seasons = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2000, 2026)]  # 0001 ... 2526

    failed = []
    for s in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{s}/E0.csv"
        try:
            r = requests.get(url, timeout=30)
            ok = r.ok and len(r.content) > 1000
            if ok:
                header = next(csv.reader(io.StringIO(r.content.decode("latin-1"))), [])
                required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
                ok = required.issubset({cell.strip() for cell in header})
        except requests.RequestException as e:
            ok, r = False, e
        if ok:
            save_download(out / f"E0_{s}.csv", r.content)
            print("ok", s)
        else:
            print("FAILED", s, getattr(r, "status_code", r))
            failed.append(s)

    print("failed seasons:", failed or "none")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
