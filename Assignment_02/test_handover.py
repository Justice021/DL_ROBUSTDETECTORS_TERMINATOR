"""Quick functional checks. From the root run python -m unittest discover -s tests."""
from pathlib import Path
import tempfile
import unittest
import csv
import numpy as np
import torch
from src.common import encode, read_json, score
from predict import predict, load_detector, ROOT
from src.logs import parse_events

class HandoverTests(unittest.TestCase):
    def setUp(self):
        self.files = []
    def temp(self):
        with tempfile.NamedTemporaryFile(suffix=".csv",delete=False) as f:
            p = Path(f.name)
        self.files.append(p)
        return p
    def tearDown(self):
        for f in self.files:
            f.unlink(missing_ok=True)

    def test_round_trip(self):
        for file in ["blocks20","format_demo"]:
            output = self.temp()
            predict(ROOT/f"examples/{file}.csv", output)
            with (ROOT/f"results/{file}_scored.csv").open(encoding="utf8") as a, output.open(encoding="utf8") as b:
                expected = list(csv.DictReader(a))
                actual = list(csv.DictReader(b))
            self.assertEqual(len(expected),len(actual))
            for left,right in zip(expected,actual):
                self.assertAlmostEqual(float(left.pop("score")),float(right.pop("score")),places=5)
                self.assertEqual(left,right)

    def test_log_syntax_and_packing(self):
        self.assertEqual(parse_events("[E5, E22, E5]"),parse_events("E5 E22 E5"))
        with self.assertRaises(ValueError):
            parse_events("E5 BAD")
        net,cfg=load_detector("events",ROOT/"models")
        rows=[("E5","E22","E9")]
        short=score(net,encode(rows,cfg["vocab"],3))
        padded=score(net,encode(rows,cfg["vocab"],cfg["length"]))
        np.testing.assert_allclose(short,padded,atol=1e-6)
        x,sizes = encode([("E9999",)],cfg["vocab"],3)
        self.assertEqual(x.tolist(),[[1,0,0]])

    def test_invalid_inputs(self):
        src, dst = self.temp(), self.temp()
        for data in ["other\nx\n","events,url\nE5,x\n","url,alert\nx,1\n","url,case\n,1\n"]:
            src.write_text(data, encoding="utf8")
            with self.assertRaises(ValueError):
                predict(src,dst)
        with self.assertRaises(ValueError):
            predict(src,src)

    def test_saved_baselines(self):
        # Only open baseline files that you created or trust.
        import joblib
        from src.logs import counts
        tf, lr = joblib.load(ROOT/"models/url_baseline.joblib")
        x = tf.transform(["https://docs.example/manual"])
        self.assertTrue(np.isfinite(lr.predict_proba(x)).all())
        vocab, lr = joblib.load(ROOT/"models/count_baseline.joblib")
        x = counts([parse_events("E5 E22 E9")],vocab)
        self.assertTrue(np.isfinite(lr.predict_proba(x)).all())

