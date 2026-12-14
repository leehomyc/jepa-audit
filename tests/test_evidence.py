import unittest
import sys
import json
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import verify as v  # noqa: E402


class Reader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.anchors.add(attrs["id"])
        for k in ["src", "href", "poster"]:
            if k in attrs:
                self.paths.add(attrs[k])


class Evidence(unittest.TestCase):
    def test_direct(self):
        res = v.official()
        self.assertEqual(res["pusht"]["four_task"]["successes"], [255, 257, 259])
        self.assertEqual(res["pusht"]["paired"]["goal"]["successes"], 41)
        self.assertEqual(res["tworoom"]["paired"]["history"]["successes"], 300)
        self.assertEqual(res["tworoom"]["unique_start_pairs"], 299)

    def test_grid(self):
        stats = v.libero()
        self.assertEqual(stats["wrong_instruction"]["suite_successes"], [8, 0, 0, 0])
        self.assertEqual(stats["no_cka"]["total"], 70)
        self.assertEqual(stats["no_forward"]["total"], 66)
        self.assertEqual(stats, v.load(v.R / "summary.json")["libero"])

    def test_probes(self):
        stats = v.controls()
        self.assertEqual(stats["reference_train_windows"], 22)
        self.assertEqual(stats["platonic_intact"]["reversed"], 122)
        self.assertEqual(stats["platonic_intact"]["adverbs"], 35)
        self.assertEqual(stats["platonic_intact"]["best"], 88)
        for m in v.MODES:
            data = v.load(v.R / "libero" / f"{m}.json")
            self.assertEqual(
                data["training_validation"],
                v.load(v.R / "libero/training.json")[m]["val_metrics"],
            )
            self.assertEqual(len(data["sha256"]), 64)

    def test_baselines(self):
        b = v.baselines()
        self.assertEqual(b["random_policy"]["pusht"]["successes"], 10)
        self.assertEqual(b["random_policy"]["tworoom"]["successes"], 63)
        self.assertEqual(b["random_policy"]["tworoom"]["by_eval_seed"], [19, 20, 24])
        self.assertGreater(b["offline_cosine"]["platonic_intact"]["margin_over_momentum"], 0.1)
        self.assertEqual(b, v.load(v.R / "summary.json")["baselines"])

    def test_robotwin(self):
        x = v.robotwin()
        self.assertEqual(x["rollouts"], 138)
        self.assertEqual(x["successes"], 0)
        self.assertEqual(x["fresh_seeds"], 14)
        self.assertEqual(x["expert_replay"], dict(n=10, successes=10))
        self.assertEqual(len(x["cells"]), 11)
        for k, g in x["offline_gripper_25"].items():
            self.assertGreater(g["model"], 0.09, k)
        self.assertEqual(x, v.load(v.R / "summary.json")["robotwin"])

    def test_physical(self):
        x = v.plate()
        self.assertEqual(x["pull"]["hand_return"], 10)
        self.assertEqual(x["pull"]["plate_return"], 0)
        self.assertEqual(x["push"]["plate_return"], 0)
        self.assertEqual(v.drawer()["hurry_beats_gentle_50"], 10)
        data = json.loads(
            (ROOT / "assets/traces.js").read_text().split("=", 1)[1].strip().rstrip(";")
        )
        for i in range(34, 44):
            row = v.load(v.R / "plate" / f"pair_{i}.json")
            for arm in ["push", "pull"]:
                for k in range(66):
                    a = data[str(i)][arm][k]
                    tr = row[arm]["xyz_m_hand_then_plate"]
                    for j, h in enumerate([1, 4]):
                        self.assertAlmostEqual(
                            a[j], 100 * (tr[106][h] - tr[106 + k][h]), places=5
                        )

    def test_publication(self):
        page = (ROOT / "index.html").read_text()
        self.assertFalse("@@" in page or "Pending" in page)
        reader = Reader()
        reader.feed(page)
        for target in reader.paths:
            if target.startswith("https://"):
                continue
            if target.startswith("#"):
                self.assertIn(target[1:], reader.anchors)
            else:
                self.assertTrue((ROOT / target).is_file(), target)
        for p in v.R.rglob("*"):
            if not p.is_file():
                continue
            s = p.read_text()
            self.assertNotIn("/home/", s)
            self.assertNotIn("/ephemeral/", s)
            self.assertNotIn("/Users/", s)

    def test_reference(self):
        d = v.load(v.R / "published/mujoco_closedloop.json")
        for arm, count in zip(v.MODES, [46, 21, 62]):
            self.assertAlmostEqual(d[arm]["overall_macro_sr"], count / 120)
            self.assertEqual(sum(round(3 * r["sr"]) for r in d[arm]["per_task"]), count)


if __name__ == "__main__":
    unittest.main()
