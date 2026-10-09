#!/usr/bin/env python3
"""Install pinned official Ubuntu 24.04 OpenCFD binaries inside this project.

Does not change the system OpenFOAM installation. Packages are verified against
the SHA256 hashes published by the official OpenCFD HTTPS repository.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import urllib.request
from pathlib import Path

PACKAGES = {
    "openfoam2512_2512.0-2_amd64.deb": ("binary-amd64", "c59e65ffd99c9143fd7c2594dc9776e9d7190124965efdb667e28677d93f3fed"),
    "openfoam2512-common_2512.0-2_all.deb": ("binary-all", "f438ecbfaff0248b9273502f3b43a6cb1b4f81c07224dbda811f1b48d989026f"),
    "openfoam2512-tutorials_2512.0-2_all.deb": ("binary-all", "4c87494c17a1381853af8a828e8df3a741d9cde5e06bb0212f3fc6940d889473"),
}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if platform.machine() != "x86_64":
        raise SystemExit("This pinned installer is for x86_64 Ubuntu 24.04.")
    project = Path(__file__).resolve().parents[1]
    root = project / ".tools/openfoam2512-root"
    cache = project / ".tools/downloads"
    cache.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for name, (architecture, digest) in PACKAGES.items():
        url = f"https://dl.openfoam.com/repos/deb/dists/noble/main/pool/2512_0/{architecture}/{name}"
        target = cache / name
        if not target.exists():
            print(f"Downloading {name}", flush=True)
            urllib.request.urlretrieve(url, target)
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            raise RuntimeError(f"Checksum mismatch for {name}")
        subprocess.run(["dpkg-deb", "-x", str(target), str(root)], check=True)
        records.append({"package": name, "url": url, "sha256": digest})
    # Resolve only the runtime dependencies missing from a Foundation-only
    # installation, extracting them privately instead of changing apt state.
    subprocess.run(["apt-get", "download", "libscotch-7.0", "libptscotch-7.0", "libboost-system1.83.0"],
                   cwd=cache, check=True)
    for target in sorted(cache.glob("lib*.deb")):
        subprocess.run(["dpkg-deb", "-x", str(target), str(root)], check=True)
        records.append({"package": target.name, "source": "Ubuntu apt repository",
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    (root / "install-provenance.json").write_text(json.dumps(records, indent=2))
    print(f"Installed OpenCFD v2512 at {root}")


if __name__ == "__main__":
    main()
