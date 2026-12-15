"""Download and extract only the official UCI Online Retail II workbook."""

import argparse
import hashlib
import logging
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/502/online%2Bretail%2Bii.zip"
WORKBOOK = "online_retail_II.xlsx"
WORKBOOK_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"


def download(output: Path) -> str:
    """Write the source workbook atomically and return its SHA-256 digest."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        archive = Path(directory) / "uci.zip"
        workbook = Path(directory) / WORKBOOK
        with urlopen(URL, timeout=90) as response, archive.open("wb") as target:
            shutil.copyfileobj(response, target)
        with ZipFile(archive) as bundle, bundle.open(WORKBOOK) as source, workbook.open("wb") as target:
            shutil.copyfileobj(source, target)
        with workbook.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != WORKBOOK_SHA256:
            raise ValueError("UCI workbook checksum changed; verify the upstream file before using it.")
        workbook.replace(output)
    return digest


def main() -> None:
    """Provide a CLI for retrieving the full official dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw") / WORKBOOK)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    digest = download(args.output)
    logging.info("Saved %s (SHA-256: %s)", args.output, digest)


if __name__ == "__main__":
    main()
