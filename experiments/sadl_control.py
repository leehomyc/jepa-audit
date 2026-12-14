"""Run one isolated intervention on a clean copy of the pinned official evaluator."""

import argparse
import shutil
import sys
import subprocess
import json
import tempfile
from pathlib import Path

SHA = "45dc31a0c7019231932fe28dce28d49037a8cdda"
OLD = '        prepared["action"] = self.model_history()'
REPLACE = {
    "goal": """        images = prepared["goal"]
        assert isinstance(images, np.ndarray) and len(images)==100 and images.ndim>=4
        prepared["goal"] = np.roll(images, 50, axis=0)
        if self.calls==1:
            n = int(np.any((images != prepared["goal"]).reshape(100,-1),axis=1).sum())
            print("GOAL_SWAPS",n,flush=True)
            assert n==100""",
    "history": """        if self.calls==1:
            pa=prepared["action"]
            prepared["action"]=np.roll(pa,50,axis=0)
            n = int(np.any((pa != prepared["action"]).reshape(100,-1),axis=1).sum())
            print("HISTORY_SWAPS",n,flush=True)""",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", choices=["pusht", "tworoom"], required=True)
    p.add_argument("--condition", choices=["history", "goal", "intact"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", default="0")
    args = p.parse_args()
    src = args.source.resolve()
    assert (
        subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
        ).strip()
        == SHA
    )
    assert not subprocess.check_output(
        ["git", "-C", str(src), "diff", "HEAD", "--", "eval", "evaluate.py", "src"]
    )
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "SADL"
        root.mkdir()
        for folder in ["eval", "src", "third_party"]:
            shutil.copytree(
                src / folder,
                root / folder,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        shutil.copy2(src / "evaluate.py", root / "evaluate.py")
        if args.condition != "intact":
            history = root / "eval/action_history.py"
            s = history.read_text()
            assert s.count(OLD) == 1
            history.write_text(s.replace(OLD, OLD + "\n" + REPLACE[args.condition]))
        subprocess.run(
            [
                sys.executable,
                str(root / "evaluate.py"),
                "--checkpoint",
                str(args.checkpoint.resolve()),
                "--data-dir",
                str(args.data.resolve()),
                "--task",
                args.task,
                "--planner",
                "direct",
                "--gpu",
                args.gpu,
                "--output",
                str(out),
            ],
            check=True,
        )
        rows = json.loads(out.read_text())["seeds"]
        assert [r["seed"] for r in rows] == [0, 1, 42]
        assert all(r["episodes"] == 100 for r in rows)


if __name__ == "__main__":
    main()
