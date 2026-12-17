# -*- coding: utf-8 -*-
"""Tests for wavesim_workbench.api_run (export a job, run it, load results)."""

import os
import shutil
import subprocess
import tempfile
import unittest

from _fixtures import DocTestCase
from wavesim_workbench import api

from wavesim_workbench import settings


class RunTests(DocTestCase):

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.mkdtemp(prefix="wavesim_api_run_")

    def tearDown(self):
        super().tearDown()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _model(self):
        sim = api.new_simulation(self.doc)
        box = self.doc.addObject("Part::Box", "Box")
        box.Length = box.Width = box.Height = 4
        box.Label = "Block"
        self.doc.recompute()
        api.create_material(sim, label="Diel", eps=2.0, bodies=["Block"])
        api.set_domain(sim, spacing=4)
        api.set_mesh(sim, cell_size=1.0, nonuniform=False)
        return sim

    def test_export_requires_geometry(self):
        api.new_simulation(self.doc)
        with self.assertRaises(api.ApiError):
            api.export_job(self.doc, workdir=self.tmp)
        with self.assertRaises(api.ApiError):
            api.export_job(self.doc)

    def test_export_run_load(self):
        self._model()
        calls = []
        info = api.export_job(self.doc, workdir=self.tmp, steps=20,
                              backend="numpy",
                              progress=lambda d, t: calls.append((d, t)))
        self.assertTrue(os.path.isfile(info["job"]))
        self.assertTrue(os.path.isfile(info["materials"]))
        self.assertEqual(info["steps"], 20)
        self.assertEqual(info["backend"], "numpy")
        self.assertGreater(info["grid"]["Nx"], 0)
        self.assertTrue(any("absorber" in w for w in info["warnings"]))
        python = settings.get_solver_python()
        if not python or not os.path.isfile(python):
            self.skipTest("Wavesim Python not configured")
        runner = api.runner_path()["runner"]
        proc = subprocess.run([python, runner, self.tmp],
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("DONE", proc.stdout)
        res = api.load_results(self.doc, workdir=self.tmp)
        self.assertEqual(res["results_group"], "Results")
        self.assertTrue(res["summary"]["ok"])
        # Loading results must not change the model fingerprint.
        fp = api.model_fingerprint(self.doc)
        api.load_results(self.doc, workdir=self.tmp)
        self.assertEqual(fp, api.model_fingerprint(self.doc))

    def test_tilted_snapshot_end_to_end(self):
        """A Custom-plane snapshot goes through job, runner and results."""
        import json

        import FreeCAD
        from wavesim_workbench import results as results_mod

        sim = self._model()
        api.add_snapshot(sim, label="Tilted", normal=[1, 0, 1],
                         center=[2, 2, 2], every_n_steps=5)
        api.export_job(self.doc, workdir=self.tmp, steps=20, backend="numpy")
        with open(os.path.join(self.tmp, "job.json"), encoding="utf-8") as fh:
            spec = json.load(fh)["monitors"]["snapshots"][0]
        self.assertEqual(len(spec["normal"]), 3)
        self.assertEqual(len(spec["center"]), 3)
        self.assertNotIn("position", spec)
        python = settings.get_solver_python()
        if not python or not os.path.isfile(python):
            self.skipTest("Wavesim Python not configured")
        runner = api.runner_path()["runner"]
        proc = subprocess.run([python, runner, self.tmp],
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        api.load_results(self.doc, workdir=self.tmp)
        leaves = [o for o in self.doc.Objects
                  if getattr(o, "Oblique", False)]
        self.assertEqual(len(leaves), 1)
        leaf = leaves[0]
        self.assertEqual((leaf.AxisX, leaf.AxisY), ("u", "v"))
        # The centre is back in world mm, on the plane the user placed.
        for got, want in zip(leaf.PlaneCenter, (2.0, 2.0, 2.0)):
            self.assertAlmostEqual(got, want, places=6)
        n = FreeCAD.Vector(1, 0, 1).normalize()
        self.assertAlmostEqual(abs(leaf.NAxis.dot(n)), 1.0, places=9)
        self.assertAlmostEqual(leaf.UAxis.dot(leaf.NAxis), 0.0, places=9)
        self.assertLess(leaf.XEdges[0], 0.0)
        self.assertGreater(leaf.XEdges[-1], 0.0)
        proj = results_mod._oblique_projections(leaf, "E", ["Ex", "Ey", "Ez"])
        self.assertEqual(sorted(proj), ["En", "Eu", "Ev"])
        # The block is sectioned by the tilted plane and drawn in u/v mm:
        # every outline vertex lies within the block's own reach of the centre.
        groups = results_mod._geometry_outlines(leaf, 1e-3)
        self.assertEqual(len(groups), 1)
        pts = [p for poly in groups[0][1] for p in poly]
        self.assertTrue(pts)
        for u, v in pts:
            self.assertLessEqual((u * u + v * v) ** 0.5, 2.0 * 3 ** 0.5 + 1e-6)


if __name__ == "__main__":
    unittest.main()
