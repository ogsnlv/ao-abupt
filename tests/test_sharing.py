"""Public examples and docs must work in an unpacked checkout with no local runs."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def test_e387_example_works_without_installed_packages(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "examples/check_e387.py")],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert "696 faces" in result.stdout
    assert all(key in result.stdout for key in ("Cl", "Cd", "Cm"))
    with (ROOT / "docs/results/e387-surface.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["is_upper"] for row in rows] == ["1"] * 348 + ["0"] * 348


def test_all_distributed_reference_files_keep_the_original_bytes():
    reference = ROOT / "data/reference/uiuc_e387_vol4"
    provenance = json.loads((reference / "download_provenance.json").read_text())
    for entry in provenance["files"]:
        data = (reference / entry["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["file"]
    catalog = json.loads((ROOT / "data/uav_airfoils/import_manifest.json").read_text())
    assert catalog["source"]["directory"] == "aerosandbox/geometry/airfoil/airfoil_database"


def test_public_documentation_links_resolve_without_local_runs():
    documents = [ROOT / path for path in ("README.md", "CONTRIBUTING.md", "ab_upt/MODEL_CHANGES.md",
                                          "data/README.md", "data/raw_airfoils/README.md")]
    documents.extend((ROOT / "docs").rglob("*.md"))
    for document in documents:
        for link in re.findall(r"\]\(([^)\s]+)\)", document.read_text(encoding="utf-8")):
            url = urlsplit(link)
            if url.scheme in ("http", "https", "mailto"):
                continue
            target = (document.parent / unquote(url.path)).resolve() if url.path else document
            assert target.is_relative_to(ROOT) and target.exists(), (document, link)
            assert not target.is_relative_to(ROOT / "work"), (document, link)
            if url.fragment and target.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert url.fragment in anchors, (document, link)
