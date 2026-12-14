"""Make exactly one change to the tangent training loss. Leaves upstream files alone."""

from pathlib import Path
import argparse
import sys
import subprocess
import difflib


def main():
    p = argparse.ArgumentParser()
    p.add_argument("condition", choices=["no_cka", "no_forward"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    path = Path("src/train.py")
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != "06d9d051a2b2f953822b526c07afe4f863726a92"
    ):
        raise ValueError("wrong revision")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "src"], check=True)
    original = path.read_text()
    before, after = {
        "no_cka": ("w_cka=0.6,", "w_cka=0.0,"),
        "no_forward": (
            "                    loss_fwd\n                    + loss_reg\n                    + 1.0 * nll_local",
            "                    0.0 * loss_fwd\n                    + loss_reg\n                    + 1.0 * nll_local",
        ),
    }[a.condition]
    assert original.count(before) == 1
    edited = original.replace(before, after)
    a.out.mkdir(parents=True)
    (a.out / "change.diff").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                edited.splitlines(True),
                fromfile="a/src/train.py",
                tofile="b/src/train.py",
            )
        )
    )
    script = a.out / "train_variant.py"
    script.write_text(edited)
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(script),
            "--modes",
            "platonic_intact",
            "--steps",
            "2200",
            "--batch-size",
            "128",
            "--seed",
            "3072",
            "--out-dir",
            str(a.out),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
