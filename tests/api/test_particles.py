# -*- coding: utf-8 -*-
"""Tests for wavesim_workbench.api_particles: particle tracking end to end.

The model is a diode: a cathode plate and an anode plate, a space-charge-limited
source on the cathode's face towards the anode, and a monitor plane between.
The physics of the run is gated by tools/check_particles.py; these tests check
what the workbench adds: the API, the job it writes (emitting surface, its
orientation, the settings) and the result leaves it builds back.
"""

import json
import os
import shutil
import subprocess
import tempfile

from _fixtures import DocTestCase
from wavesim_workbench import api
from wavesim_workbench import settings


class ParticleTests(DocTestCase):

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.mkdtemp(prefix="wavesim_api_particles_")

    def tearDown(self):
        super().tearDown()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _box(self, label, pos, size):
        import FreeCAD
        box = self.doc.addObject("Part::Box", label)
        box.Label = label
        box.Length, box.Width, box.Height = size
        box.Placement.Base = FreeCAD.Vector(*pos)
        return box

    def _diode(self):
        sim = self.new_sim(mode="particles")
        self._box("Cathode", (0, 0, 0), (6, 6, 1))
        # Wider than the cathode: the beam's edge spreads a little.
        self._box("Anode", (-2, -2, 11), (10, 10, 1))
        self.doc.recompute()
        api.assign_material(sim, ["Cathode", "Anode"], "PEC")
        api.set_potential(sim, body="Cathode", volts=0)
        api.set_potential(sim, body="Anode", volts="1 kV")
        api.set_domain(sim, spacing={"x0": 1, "x1": 1, "y0": 1, "y1": 1,
                                     "z0": 0, "z1": 0},
                       es_boundaries="symmetry")
        api.set_mesh(sim, cell_size=0.5, nonuniform=False)
        return sim

    def test_particle_objects_need_particle_mode(self):
        sim = self.new_sim(mode="electrostatic")
        self._box("Cathode", (0, 0, 0), (6, 6, 1))
        self.doc.recompute()
        with self.assertRaises(api.ApiError):
            api.add_particle_source(sim, faces="Cathode:Face6")
        with self.assertRaises(api.ApiError):
            api.add_particle_monitor(sim)

    def test_source_by_selector_and_settings(self):
        sim = self._diode()
        res = api.add_particle_source(
            sim, faces={"body": "Cathode", "select": {"normal": "+z"}},
            model="scl", start_points_per_cell=2)
        self.assertEqual(res["model"], "space_charge_limited")
        self.assertEqual(res["species"], "electron")
        self.assertEqual(len(res["faces"]), 1)
        self.assertAlmostEqual(res["area_mm2"], 36.0, places=6)
        # 36 mm² of 0.5 mm cells, 2 per cell.
        self.assertEqual(res["start_points"], 288)
        with self.assertRaises(api.ApiError):
            api.set_particle_source(res["source"], start_points_per_cell=0)
        with self.assertRaises(api.ApiError):
            api.add_particle_source(sim, faces="Cathode:Edge1")
        with self.assertRaises(api.ApiError):
            api.add_particle_source(sim, faces="Cathode:Face6", model="magic")
        res = api.set_particle_source(res["source"], species="ion",
                                      ion_charge_state=2, ion_mass_amu=4)
        self.assertEqual(res["species"], "ion +2 (4 u)")
        with self.assertRaises(api.ApiError):
            api.set_particle_source(res["source"], species="muon")
        out = api.set_particle_settings(sim, space_charge=False)
        self.assertFalse(out["SpaceCharge"])
        with self.assertRaises(api.ApiError):
            api.set_particle_settings(sim, relaxation=0)

    def test_round_cathode_starts_evenly(self):
        # A flat disc's own tessellation has no points inside it, and a
        # mesher grades its triangles; the start points are spread evenly
        # by area instead, so as many start beyond 0.7 R as an even spread
        # puts there, and as many in the middle.
        import numpy as np
        from wavesim_workbench import particles as pm

        sim = self.new_sim(mode="particles")
        cyl = self.doc.addObject("Part::Cylinder", "Cathode")
        cyl.Radius, cyl.Height = 5.0, 1.0
        self.doc.recompute()
        res = api.add_particle_source(
            sim, faces={"body": "Cathode", "select": {"normal": "+z"}})
        src = self.doc.getObjectsByLabel(res["source"])[0]
        nodes = [np.arange(-6.0, 6.01, 0.25)] * 2 + [np.arange(-1.0, 3.01, 0.25)]
        pts, normals, areas = pm.start_points(src, nodes)
        r = np.hypot(*np.asarray(pts)[:, :2].T)
        self.assertAlmostEqual(np.mean(r > 3.5), 1.0 - 0.7 ** 2, delta=0.04)
        self.assertAlmostEqual(np.mean(r < 2.5), 0.5 ** 2, delta=0.03)
        # pi * 25 mm² / (0.25 mm)² cells: about 1257 start points.
        self.assertTrue(1100 <= len(pts) <= 1400, len(pts))
        self.assertAlmostEqual(sum(areas), np.pi * 25.0, places=6)
        self.assertTrue(np.allclose(normals, [0, 0, 1]))

    def test_export_run_load(self):
        sim = self._diode()
        api.add_particle_source(
            sim, faces={"body": "Cathode", "select": {"normal": "+z"}},
            model="space_charge_limited", label="Emitter")
        # Protons from the anode, back to the cathode, in the same run.
        api.add_particle_source(
            sim, faces={"body": "Anode", "select": {"normal": "-z"}},
            species="proton", current=1e-4, label="Protons")
        api.add_particle_monitor(sim, center=[3, 3, 6], normal="z",
                                 label="Mid")
        api.set_particle_settings(sim, beam_magnetic_field=False,
                                  max_iterations=40)
        info = api.export_job(self.doc, workdir=self.tmp)
        with open(info["job"], encoding="utf-8") as fh:
            job = json.load(fh)
        self.assertEqual(job["mode"], "particles")
        self.assertFalse(job["electrostatic"]["capacitance"])
        emitter, protons = job["particles"]["emitters"]
        self.assertEqual(emitter["name"], "Emitter")
        self.assertEqual(emitter["species"]["name"], "electron")
        self.assertEqual(protons["species"]["name"], "proton")
        # Every point emits along +z, towards the anode, from the face.
        import numpy as np
        pts = np.asarray(emitter["points"])
        self.assertTrue(np.allclose(emitter["normals"], [0, 0, 1]))
        self.assertTrue(np.allclose(pts[:, 2], pts[0, 2]))
        self.assertTrue(np.allclose(protons["normals"], [0, 0, -1]))
        # One start point per 0.5 mm cell of the 6 x 6 mm face, about.
        self.assertTrue(130 <= len(pts) <= 160, len(pts))
        self.assertAlmostEqual(sum(emitter["areas"]), 36e-6, places=12)
        self.assertEqual(job["particles"]["monitors"][0]["normal"], [0, 0, 1])

        python = settings.get_solver_python()
        if not python or not os.path.isfile(python):
            self.skipTest("Wavesim Python not configured")
        runner = api.runner_path()["runner"]
        proc = subprocess.run([python, runner, self.tmp],
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        res = api.load_results(self.doc, workdir=self.tmp)
        pt = res["summary"]["particles"]
        self.assertTrue(pt["converged"])
        collected = sum(pt["current_by_target"].values())
        self.assertAlmostEqual(collected + pt["unfinished_current"],
                               pt["emitted_current"], delta=1e-12)
        electrons = pt["emitted_current"] - 1e-4
        self.assertGreater(pt["current_by_target"].get("Anode", 0.0),
                           0.95 * electrons)
        # The protons leave the whole 10 x 10 mm anode face: part land on
        # the 6 x 6 mm cathode, the rest pass it to the domain's edge.
        elsewhere = sum(i for name, i in pt["current_by_target"].items()
                        if name != "Anode")
        self.assertAlmostEqual(elsewhere, 1e-4, delta=1e-6)
        self.assertGreater(pt["current_by_target"].get("Cathode", 0.0), 2e-5)
        self.assertEqual([e["species"]["name"] for e in pt["emitters"]],
                         ["electron", "proton"])

        group = self.doc.getObjectsByLabel("Results")[0]
        kinds = sorted(str(getattr(o, "ResultKind", "")) for o in group.Group)
        self.assertEqual(kinds.count("particle_trajectories"), 1)
        self.assertEqual(kinds.count("particle_report"), 1)
        from wavesim_workbench import particle_results as pr
        report = pr.report_html(pt)
        for text in ("Emitter", "Protons", "proton", "Anode", "Mid"):
            self.assertIn(text, report)
        traj = next(o for o in group.Group
                    if getattr(o, "ResultKind", "") == "particle_trajectories")
        self.assertGreater(traj.EnergyMax, 900.0)
        # Electrons end on the anode face, some protons on the cathode's (the
        # rest leave the domain), in world coordinates.
        x, y, z, off = pr._load(traj, "traj_x", "traj_y", "traj_z",
                                "traj_offsets")
        _wx, _wy, wz = pr._world_mm(traj, x, y, z)
        ends = wz[off[1:] - 1]
        self.assertTrue(np.any(np.isclose(ends, 11.0, atol=1e-6)))
        self.assertTrue(np.any(np.isclose(ends, 1.0, atol=1e-6)))
