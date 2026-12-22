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
        self._box("Anode", (0, 0, 11), (6, 6, 1))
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
            model="scl", subdivisions=3)
        self.assertEqual(res["model"], "space_charge_limited")
        self.assertEqual(len(res["faces"]), 1)
        self.assertAlmostEqual(res["area_mm2"], 36.0, places=6)
        with self.assertRaises(api.ApiError):
            api.add_particle_source(sim, faces="Cathode:Edge1")
        with self.assertRaises(api.ApiError):
            api.add_particle_source(sim, faces="Cathode:Face6", model="magic")
        out = api.set_particle_settings(sim, species="proton",
                                        space_charge=False)
        self.assertEqual(out["ParticleSpecies"], "Proton")
        self.assertFalse(out["SpaceCharge"])
        with self.assertRaises(api.ApiError):
            api.set_particle_settings(sim, relaxation=0)

    def test_export_run_load(self):
        sim = self._diode()
        api.add_particle_source(
            sim, faces={"body": "Cathode", "select": {"normal": "+z"}},
            model="space_charge_limited", label="Emitter")
        api.add_particle_monitor(sim, center=[3, 3, 6], normal="z",
                                 label="Mid")
        api.set_particle_settings(sim, beam_magnetic_field=False,
                                  max_iterations=40)
        info = api.export_job(self.doc, workdir=self.tmp)
        with open(info["job"], encoding="utf-8") as fh:
            job = json.load(fh)
        self.assertEqual(job["mode"], "particles")
        self.assertFalse(job["electrostatic"]["capacitance"])
        emitter = job["particles"]["emitters"][0]
        self.assertEqual(emitter["name"], "Emitter")
        # Every triangle emits along +z, towards the anode.
        import numpy as np
        v = np.asarray(emitter["vertices"])
        t = np.asarray(emitter["triangles"])
        n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        self.assertTrue(np.all(n[:, 2] > 0) and np.allclose(n[:, :2], 0))
        self.assertEqual(job["particles"]["monitors"][0]["normal"], [0, 0, 1])
        self.assertEqual(job["particles"]["species"]["name"], "electron")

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
        self.assertGreater(pt["current_by_target"].get("Anode", 0.0),
                           0.95 * pt["emitted_current"])

        group = self.doc.getObjectsByLabel("Results")[0]
        kinds = sorted(str(getattr(o, "ResultKind", "")) for o in group.Group)
        for kind in ("particle_trajectories", "particle_collected",
                     "particle_iteration", "particle_monitor"):
            self.assertIn(kind, kinds)
        traj = next(o for o in group.Group
                    if getattr(o, "ResultKind", "") == "particle_trajectories")
        self.assertGreater(traj.EnergyMax, 900.0)
        # The trajectories end on the anode face, in world coordinates.
        from wavesim_workbench import particle_results as pr
        x, y, z, off = pr._load(traj, "traj_x", "traj_y", "traj_z",
                                "traj_offsets")
        _wx, _wy, wz = pr._world_mm(traj, x, y, z)
        ends = wz[off[1:] - 1]
        self.assertTrue(np.allclose(ends, 11.0, atol=1e-6), ends[:5])
