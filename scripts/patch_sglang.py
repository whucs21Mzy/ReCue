"""Apply the LLaVA tree-verification fix to the paper's SGLang revision."""

import argparse
import subprocess
from pathlib import Path

REVISION = "1908e47d66eeacfcd1f64e767a98ee907aaf0f39"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    checkout = args.checkout.resolve(strict=True)
    patch = Path(__file__).resolve().parents[1] / "patches" / "sglang.patch"

    def git(*arguments, **kwargs):
        return subprocess.run(["git", "-C", str(checkout), *arguments], **kwargs)

    revision = git("rev-parse", "HEAD", capture_output=True, text=True, check=True).stdout.strip()
    if revision != REVISION:
        parser.error(f"Expected SGLang revision {REVISION}; found {revision}")
    if git("apply", "--reverse", "--check", str(patch), capture_output=True).returncode == 0:
        print("SGLang patch already applied")
        return
    git("apply", "--check", str(patch), check=True)
    git("apply", str(patch), check=True)
    print("SGLang patch applied")


if __name__ == "__main__":
    main()
