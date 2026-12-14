"""Launch Sun's unmodified src/train_mixed.py on RoboTwin handover_block data.
Only additions: (1) register task name 'handover' in protocol.FOUR (used for the split seed),
(2) a cells file built from Sun's own protocol.COMMON (4 ranks x 64 = global batch 256, SADL 0.01, SIGReg 0.015, ...).
Usage (torchrun --nproc_per_node 4): train_rt.py <cell_name> <h5> <out_dir> <epochs> [key=value ...]"""
import json, os, runpy, sys
from pathlib import Path
SRC = Path(os.environ["JEPA_WORK"]) / "sun/SADL_rt/src"
sys.path.insert(0, str(SRC))
import protocol
if "handover" not in protocol.FOUR:
    protocol.FOUR.append("handover")
cell, h5, out, epochs = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
c = dict(protocol.COMMON, id=cell, tasks=["handover"], objective="intact", sampling="balanced",
         downstream="transformer_mlp", epoch="largest_task_once_with_smaller_task_repeats", epochs=epochs)
for kv in sys.argv[5:]:
    k, v = kv.split("="); c[k] = type(c[k])(v) if not isinstance(c[k], bool) else v == "true"
protocol.validate(c)
out.mkdir(parents=True, exist_ok=True)
(out.parent / f"{cell}_matrix.json").write_text(json.dumps({cell: c}, indent=2))
(out.parent / f"{cell}_datasets.json").write_text(json.dumps({"handover": {"train": h5}}))
sys.argv = [str(SRC / "train_mixed.py"), "--matrix", str(out.parent / f"{cell}_matrix.json"), "--cell", cell,
            "--datasets", str(out.parent / f"{cell}_datasets.json"), "--output", str(out)]
runpy.run_path(str(SRC / "train_mixed.py"), run_name="__main__")
