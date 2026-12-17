# -*- coding: utf-8 -*-
"""Tests for chains (wavesim_workbench.api_chain / wavesim_workbench.chain).

Two small member documents are built and saved, each with a lumped port whose
drive is a chain interface; a chain document joins them. What is locked in:
the drive reaches the job, the wiring/elements/netlist bookkeeping, the
refusals (unwired terminals, unsupported netlist lines), the exported chain
folder, and -- with the solver Python configured -- a real ``runner.py
--chain`` run loaded back into the chain and a member document.
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest

import FreeCAD

from wavesim_workbench import api
from wavesim_workbench import settings


def _member(path, label, with_source):
    """Save a member document at *path*: a dielectric block, optionally a
    point source, and a lumped chain port called 'io' in the air beside it."""
    doc = FreeCAD.newDocument(label)
    try:
        sim = api.new_simulation(doc)
        box = doc.addObject("Part::Box", "Box")
        box.Length = box.Width = box.Height = 4
        box.Label = "Block"
        doc.recompute()
        api.create_material(sim, label="Diel", eps=2.0, bodies=["Block"])
        api.set_domain(sim, spacing=4)
        api.set_mesh(sim, cell_size=1.0, nonuniform=False)
        if with_source:
            api.add_source(sim, position=[2, 2, 6],
                           excitation={"type": "gaussian", "fmax": "60 GHz"})
        api.add_lumped_port(sim, points=[[1, 1, 5], [1, 1, 6]], drive="chain",
                            interface="io", resistance=None)
        doc.saveAs(path)
    finally:
        FreeCAD.closeDocument(doc.Name)


class ChainTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="wavesim_api_chain_")
        cls.file_a = os.path.join(cls.tmp, "left.FCStd")
        cls.file_b = os.path.join(cls.tmp, "right.FCStd")
        _member(cls.file_a, "left", with_source=True)
        _member(cls.file_b, "right", with_source=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.chain = api.new_chain()
        self.doc = self.chain.Document

    def tearDown(self):
        for doc in list(FreeCAD.listDocuments().values()):
            try:
                FreeCAD.closeDocument(doc.Name)
            except Exception:
                pass

    def _members(self):
        a = api.add_chain_member(self.chain, file=self.file_a)
        b = api.add_chain_member(self.chain, file=self.file_b)
        return a, b

    def test_chain_drive_reaches_the_job(self):
        from wavesim_workbench import commands
        from wavesim_workbench import lumped_port as lumped_mod

        doc = FreeCAD.openDocument(self.file_a)
        port = lumped_mod.find_lumped_ports(commands.active_simulation(doc))[0]
        spec = lumped_mod.lumped_port_spec(port, (0.0, 0.0, 0.0))
        self.assertEqual(spec["drive"], "chain")
        self.assertEqual(spec["interface"], "io")
        self.assertNotIn("resistance", spec)
        with self.assertRaises(api.ApiError):
            api.add_lumped_port(doc, points=[[3, 3, 5], [3, 3, 6]],
                                drive="chain", interface="io")

    def test_members_wiring_and_netlist(self):
        a, b = self._members()
        self.assertEqual(a["interfaces"], [["io", "lumped"]])
        self.assertEqual(b["member"], "right")
        report = api.validate_chain(self.chain)
        self.assertFalse(report["ok"])
        self.assertTrue(any("not wired" in e for e in report["errors"]))

        nodes = api.connect_interfaces(self.chain, a="left.io", b="right.io")
        api.add_chain_element(self.chain, line="R1 {} {} 25".format(
            nodes["plus_node"], nodes["minus_node"]))
        listing = api.list_chain(self.chain)
        self.assertEqual(sorted(listing["nodes"][nodes["plus_node"]]),
                         ["left.io+", "right.io+"])
        self.assertEqual(listing["port_nodes"]["left.io"],
                         [nodes["plus_node"], nodes["minus_node"]])
        text = api.chain_netlist(self.chain)
        self.assertIn("R1 {} {} 25".format(nodes["plus_node"],
                                           nodes["minus_node"]), text)
        with self.assertRaises(api.ApiError):
            api.add_chain_element(self.chain, line="V1 n1 0 1")
        with self.assertRaises(api.ApiError):
            api.add_chain_element(self.chain, line="R1 n1 0 5")
        with self.assertRaises(api.ApiError):
            api.connect_interfaces(self.chain, a="left.io", b="left.nope")

        report = api.validate_chain(self.chain)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(len(report["members"]), 2)
        self.assertGreater(report["total_cells"], 0)
        self.assertGreater(report["dt_s"], 0.0)

    def test_user_netlist_needs_port_nodes(self):
        self._members()
        deck = os.path.join(self.tmp, "user.cir")
        with open(deck, "w") as fh:
            fh.write("* user\nR1 a b 10\n.end\n")
        api.set_chain_circuit(self.chain, source="file", file=deck)
        report = api.validate_chain(self.chain)
        self.assertTrue(any("has no nodes" in e for e in report["errors"]))
        api.set_chain_circuit(self.chain, port_nodes={
            "left.io": ["a", "0"], "right.io": ["b", "0"]})
        self.assertTrue(api.validate_chain(self.chain)["ok"])

    def test_export_run_load(self):
        self._members()
        nodes = api.connect_interfaces(self.chain, a="left.io", b="right.io")
        api.set_chain_circuit(self.chain, max_time="0.03 ns",
                              save_nodes=[nodes["plus_node"]])
        workdir = os.path.join(self.tmp, "run")
        info = api.export_chain_job(self.chain, workdir=workdir)
        with open(info["chain_json"]) as fh:
            spec = json.load(fh)
        self.assertEqual([m["name"] for m in spec["members"]],
                         ["left", "right"])
        self.assertEqual(spec["max_time"], 0.03e-9)
        for folder in info["members"]:
            with open(os.path.join(workdir, folder, "job.json")) as fh:
                job = json.load(fh)
            self.assertEqual(job["lumped_ports"][0]["drive"], "chain")

        python = settings.get_solver_python()
        if not python or not os.path.isfile(python):
            self.skipTest("Wavesim Python not configured")
        runner = api.runner_path()["runner"]
        proc = subprocess.run([python, runner, "--chain", workdir],
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        member_doc = FreeCAD.openDocument(self.file_b)
        loaded = api.load_chain_results(self.chain, workdir=workdir)
        self.assertEqual(loaded["results_group"], "Results")
        self.assertEqual(loaded["members"], ["right"])
        from wavesim_workbench import commands
        from wavesim_workbench import results as results_mod
        self.assertIsNotNone(results_mod.find_results(
            commands.active_simulation(member_doc)))


if __name__ == "__main__":
    unittest.main()
