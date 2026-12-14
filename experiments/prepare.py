"""Download only the named revisions into the specified external scratch directory."""

from pathlib import Path
import argparse
import json
import hashlib
import subprocess
from huggingface_hub import snapshot_download
import yaml

SADL = "45dc31a0c7019231932fe28dce28d49037a8cdda"


def clone(repo, path, sha):
    if not path.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/" + repo + ".git", str(path)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(path), "checkout", "--detach", sha], check=True
        )
    if (
        subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        != sha
    ):
        raise ValueError(f"Different revision at {path}. Use an empty workspace.")
    subprocess.run(
        ["git", "-C", str(path), "diff", "--exit-code", "HEAD", "--"], check=True
    )


def checksum(path, expected):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def official(root):
    clone("zju3dv/SADL", root / "SADL", SADL)
    hf = root / "hf"
    snapshot_download(
        "DavidSunok/SADL",
        revision="d44b6a05eeebe8e6c3440f038cb549b058c8c156",
        local_dir=str(hf),
        allow_patterns=[
            "CHECKPOINTS_SHA256.txt",
            "datasets/SHA256SUMS",
            "datasets/tworoom.h5",
            "datasets/pusht_expert_train.h5",
            "checkpoints/intact/*/seed*/tworoom/*",
            "checkpoints/intact/*/seed*/pusht/*",
        ],
    )
    for folder, manifest, count in [
        (hf / "checkpoints", hf / "CHECKPOINTS_SHA256.txt", 12),
        (hf / "datasets", hf / "datasets/SHA256SUMS", 2),
    ]:
        n = 0
        for line in manifest.read_text().splitlines():
            h, rel = line.split()
            if (folder / rel).exists():
                if folder.name == "checkpoints" and not (
                    rel.startswith("./intact/")
                    and ("/pusht/" in rel or "/tworoom/" in rel)
                ):
                    continue
                if folder.name == "datasets" and rel not in (
                    "tworoom.h5",
                    "pusht_expert_train.h5",
                ):
                    continue
                checksum(folder / rel, h)
                n += 1
        assert n == count, n
    for source in (hf / "checkpoints/intact").glob("*/seed*/*"):
        if not source.is_dir() or source.name not in ("pusht", "tworoom"):
            continue
        dst = root / "ckpt_json" / source.relative_to(hf / "checkpoints/intact")
        dst.mkdir(parents=True, exist_ok=True)
        for name in [
            "weights_epoch_1.pt",
            "config.yaml",
            "training_config.json",
            "action_stats.json",
        ]:
            if not (dst / name).exists():
                (dst / name).symlink_to(source / name)
            assert (dst / name).resolve() == (source / name).resolve()
        config = yaml.safe_load((source / "config.yaml").read_text())
        (dst / "config.json").write_text(json.dumps(config, indent=1))
        assert json.loads((dst / "config.json").read_text()) == config


def libero(root):
    repo = root / "open_solved_jepa"
    clone(
        "vanwayplus/open_solved_jepa", repo, "06d9d051a2b2f953822b526c07afe4f863726a92"
    )
    clone("zju3dv/SADL", repo / "third_party/SADL", SADL)
    clone(
        "Lifelong-Robot-Learning/LIBERO",
        root / "LIBERO",
        "8f1084e3132a39270c3a13ebe37270a43ece2a01",
    )
    data = repo / "data/libero"
    snapshot_download(
        "yifengzhu-hf/LIBERO-datasets",
        repo_type="dataset",
        revision="f13aa24a3da8c43c7225569f28c562979fa0e35a",
        allow_patterns=[
            "libero_spatial/*",
            "libero_object/*",
            "libero_goal/*",
            "libero_10/*",
        ],
        local_dir=str(data),
    )
    assert len(list(data.glob("libero_*/*.hdf5"))) == 40
    base = root / "LIBERO/libero/libero"
    cfg = repo / ".libero_cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "config.yaml").write_text(
        yaml.safe_dump(
            dict(
                benchmark_root=str(base),
                bddl_files=str(base / "bddl_files"),
                init_states=str(base / "init_files"),
                datasets=str(data),
                assets=str(base / "assets"),
            )
        )
    )
    # Model loaders use the default branch when offline. Give each model an isolated, pinned cache.
    for model, sha in [
        ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"),
        ("timm/resnet18.a1_in1k", "491b427b45c94c7fb0e78b5474cc919aff584bbf"),
    ]:
        cache = root / "hf/hub"
        snapshot_download(
            model,
            revision=sha,
            cache_dir=str(cache),
            allow_patterns=[
                "*.json",
                "*.model",
                "model.safetensors",
                "pytorch_model.bin",
                "*.txt",
            ],
        )
        refs = cache / ("models--" + model.replace("/", "--")) / "refs"
        refs.mkdir(exist_ok=True)
        (refs / "main").write_text(sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("track", choices=["libero", "official"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (official if a.track == "official" else libero)(root)
