"""Regression checks for the pymss window optimizations. No model download."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import separer_msst as worker


class Config(dict):
    __getattr__ = dict.__getitem__


class WindowModel:
    """Small CPU oracle. The output depends on the entire window, even
    outside a sample's immediate vicinity, and is nonzero on silence.
    """
    config = Config(audio=Config(chunk_size=32), inference=Config(overlap_size=8, batch_size=1))
    omnifrog_exact_windows = True

    def separate(self, mix, pbar=False):
        self.seen = len(mix)
        x = np.pad(mix, 8, mode="reflect")
        y = np.zeros((len(x), 2), np.float32)
        for start in range(0, len(x), 24):
            part = x[start:start+32]
            v = part.sum() + np.arange(len(part), dtype=np.float32)
            y[start:start+len(v), 0] += v
            y[start:start+len(v), 1] += v * -0.5
        return {"voice": y[8:-8]}


class Windows(unittest.TestCase):
    def test_exact_zero_hops(self):
        sep = WindowModel()
        rng = np.random.default_rng(42)
        for n in (5, 6, 12, 47):
            for tail in (0, 1, 23):
                x = np.zeros((n*24+tail, 1), np.float32)
                if n > 10:
                    x[6*24:7*24] = rng.normal(size=(24, 1))
                    x[9*24] = -0.0
                    x[10*24] = np.nextafter(np.float32(0), np.float32(1))
                want = worker.predict_pymss(sep, x)
                got = worker.stems_pymss(sep, x)
                if n > 5:
                    self.assertLess(sep.seen, len(x))
                for a, b in zip(want, got):
                    np.testing.assert_array_equal(a.view("u4"), b.view("u4"))
                sep.omnifrog_exact_windows = False
                worker.stems_pymss(sep, x)
                self.assertEqual(sep.seen, len(x))
                sep.omnifrog_exact_windows = True

    def test_no_threshold(self):
        x = np.zeros((6, 24), np.float32)
        for sample in [-0.0, np.nextafter(np.float32(0), np.float32(1)), 1e-8]:
            x[2, 1] = sample
            self.assertEqual(worker.compact_silence(x.reshape(-1, 1), 24)[1], [])

    @patch.object(worker, "pic_vram")
    def test_prefix_and_last_block_match_an_uninterrupted_pass(self, _peak):
        sep = WindowModel()
        ctx = sep, worker._ProgresPymss(), 2
        sr = 480
        block, window, ahead, _ = worker.grille_pymss(sep, 2, sr)
        _, _, held = worker.prime_plan(ctx, sr)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.wav"
            x = np.random.default_rng(15).normal(0, 0.1, block + window + 19).astype("f4")
            x[32:340] = 0
            sf.write(path, x, sr, subtype="PCM_24")
            sep.omnifrog_exact_windows = False
            worker.element_pymss(ctx, tmp, path, 0, 1, "0")
            sep.omnifrog_exact_windows = True
            worker.prime_suivi(ctx, "out", sr, held, path)
            results = {"voix": [], "sansvoix": []}
            for count, last in [(block + ahead, False), (len(x), True)]:
                worker.bloc_suivi(ctx, tmp, "out", sr, count, last, [path], "0")
                for name, pieces in results.items():
                    pieces.append(sf.read(Path(tmp) / f"out.{name}.wav", dtype="float32")[0])
            self.assertNotIn("out", worker.SUIVIS)
            for name, pieces in results.items():
                stereo = sf.read(Path(tmp) / f"in.{name}.wav", dtype="float32")[0]
                ref = np.zeros(len(x), np.float32)
                for side in stereo.T:
                    ref += side
                ref /= 2
                np.testing.assert_array_equal(ref.view("u4"), np.concatenate(pieces).view("u4"))


if __name__ == "__main__":
    unittest.main()
