# -*- coding: utf-8 -*-
"""The Chain task panel and the chain commands (GUI half of
:mod:`wavesim_workbench.chain`).

The panel has four tabs:

* **Members** -- the simulation documents in the chain, what each was found to
  hold (interfaces, cells, time step), and Add / Remove / Open / Re-read.
* **Wiring** -- "Connect A to B" joins two interfaces (``+`` to ``+``, ``-``
  to ``-``, or crossed); the node table names the nodes (double-click to
  rename) and lists what is on each; R, L and C elements go between nodes.
  Terminals left unwired are listed, because a run refuses them.
* **Circuit** -- where the circuit comes from (the wiring, the wiring plus an
  include file, or a user netlist file with per-interface nodes), a template
  export, and a live preview of the netlist with what the built-in solver
  cannot read.
* **Run** -- the simulated time, the nodes to record, and Validate.

Every edit is applied to the document straight away (one undo step each), so
the panel only has a Close button.
"""

import os

import FreeCAD
import FreeCADGui as Gui

from wavesim_workbench import chain as chain_mod

try:
    from PySide import QtWidgets, QtCore
except ImportError:  # older FreeCAD shims expose widgets under QtGui
    from PySide import QtGui as QtWidgets
    from PySide import QtCore

_TITLE = "Wavesim Chain"


def _err(parent, text):
    QtWidgets.QMessageBox.warning(parent, _TITLE, text)


def _edit(chain, title, func, *args):
    """Run *func* in one undo step; report a ChainError instead of raising."""
    doc = chain.Document
    doc.openTransaction(title)
    try:
        result = func(*args)
    except chain_mod.ChainError as exc:
        doc.abortTransaction()
        _err(Gui.getMainWindow(), str(exc))
        return None
    doc.commitTransaction()
    doc.recompute()
    return result


class TaskChainPanel(object):
    """Members / Wiring / Circuit / Run (see the module docstring)."""

    def __init__(self, chain):
        self.chain = chain
        self.form = QtWidgets.QWidget()
        self.form.setWindowTitle("Chain")
        outer = QtWidgets.QVBoxLayout(self.form)
        self.tabs = QtWidgets.QTabWidget()
        outer.addWidget(self.tabs)
        self._build_members()
        self._build_wiring()
        self._build_circuit()
        self._build_run()
        self.refresh()

    # -- Members ----------------------------------------------------------- #

    def _build_members(self):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        self.member_table = QtWidgets.QTableWidget(0, 5)
        self.member_table.setHorizontalHeaderLabels(
            ["Member", "Interfaces", "Cells", "dt (ps)", "Status"])
        self.member_table.horizontalHeader().setStretchLastSection(True)
        self.member_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self.member_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.member_table)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Add...", self._add_members),
                           ("Remove", self._remove_member),
                           ("Open", self._open_member),
                           ("Re-read all", self._rescan)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        lay.addLayout(row)
        self.member_footer = QtWidgets.QLabel("")
        self.member_footer.setWordWrap(True)
        lay.addWidget(self.member_footer)
        note = QtWidgets.QLabel(
            "A member is a simulation document. Its Lumped and Waveguide Ports "
            "whose drive is 'Chain interface' are what the chain can connect. "
            "All members run together, at the smallest of their time steps.")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.tabs.addTab(page, "Members")

    def _selected_member(self):
        rows = self.member_table.selectionModel().selectedRows()
        mems = chain_mod.members(self.chain)
        if not rows or rows[0].row() >= len(mems):
            return None
        return mems[rows[0].row()]

    def _add_members(self):
        start = os.path.dirname(str(self.chain.Document.FileName or "")) \
            or os.path.expanduser("~")
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self.form, "Add simulation documents to the chain", start,
            "FreeCAD documents (*.FCStd)")
        for path in paths:
            _edit(self.chain, "Wavesim: Add Chain Member", chain_mod.add_member,
                  self.chain, path)
        self.refresh()

    def _remove_member(self):
        member = self._selected_member()
        if member is None:
            return
        _edit(self.chain, "Wavesim: Remove Chain Member",
              chain_mod.remove_member, self.chain, member)
        self.refresh()

    def _open_member(self):
        member = self._selected_member()
        if member is not None and member.ViewObject is not None:
            member.ViewObject.Proxy.doubleClicked(member.ViewObject)

    def _rescan(self):
        self._report = _edit(self.chain, "Wavesim: Re-read Chain Members",
                             chain_mod.validate, self.chain)
        self.refresh(keep_report=True)

    # -- Wiring ------------------------------------------------------------ #

    def _build_wiring(self):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)

        box = QtWidgets.QGroupBox("Connect two interfaces")
        grid = QtWidgets.QGridLayout(box)
        self.iface_a = QtWidgets.QComboBox()
        self.iface_b = QtWidgets.QComboBox()
        self.swap = QtWidgets.QCheckBox("Swap polarity (+ to -)")
        connect = QtWidgets.QPushButton("Connect")
        connect.clicked.connect(self._connect)
        grid.addWidget(QtWidgets.QLabel("A:"), 0, 0)
        grid.addWidget(self.iface_a, 0, 1)
        grid.addWidget(QtWidgets.QLabel("B:"), 1, 0)
        grid.addWidget(self.iface_b, 1, 1)
        grid.addWidget(self.swap, 2, 1)
        grid.addWidget(connect, 2, 2)
        lay.addWidget(box)

        lay.addWidget(QtWidgets.QLabel(
            "Nodes (double-click a name to rename; terminals on one node are "
            "wired together):"))
        self.node_table = QtWidgets.QTableWidget(0, 2)
        self.node_table.setHorizontalHeaderLabels(["Node", "Terminals"])
        self.node_table.horizontalHeader().setStretchLastSection(True)
        self.node_table.itemChanged.connect(self._node_renamed)
        lay.addWidget(self.node_table)
        drop = QtWidgets.QPushButton("Remove node (unwires its terminals)")
        drop.clicked.connect(self._remove_node)
        lay.addWidget(drop)

        ebox = QtWidgets.QGroupBox("Elements between nodes")
        elay = QtWidgets.QVBoxLayout(ebox)
        self.element_list = QtWidgets.QListWidget()
        elay.addWidget(self.element_list)
        add = QtWidgets.QHBoxLayout()
        self.el_kind = QtWidgets.QComboBox()
        self.el_kind.addItems(["R", "L", "C"])
        self.el_n1 = QtWidgets.QComboBox()
        self.el_n1.setEditable(True)
        self.el_n2 = QtWidgets.QComboBox()
        self.el_n2.setEditable(True)
        self.el_value = QtWidgets.QLineEdit()
        self.el_value.setPlaceholderText("value, e.g. 50, 1n, 0.2p")
        add_btn = QtWidgets.QPushButton("Add")
        add_btn.clicked.connect(self._add_element)
        for widget in (self.el_kind, self.el_n1, self.el_n2, self.el_value,
                       add_btn):
            add.addWidget(widget)
        elay.addLayout(add)
        rm = QtWidgets.QPushButton("Remove element")
        rm.clicked.connect(self._remove_element)
        elay.addWidget(rm)
        lay.addWidget(ebox)

        self.unwired = QtWidgets.QLabel("")
        self.unwired.setWordWrap(True)
        lay.addWidget(self.unwired)
        self.tabs.addTab(page, "Wiring")

    def _interfaces(self):
        return [(m, name) for m, name, _k in chain_mod.terminals(self.chain)]

    def _connect(self):
        ifaces = self._interfaces()
        a, b = self.iface_a.currentIndex(), self.iface_b.currentIndex()
        if a < 0 or b < 0 or a == b:
            _err(self.form, "Pick two different interfaces.")
            return
        (ma, ia), (mb, ib) = ifaces[a], ifaces[b]
        _edit(self.chain, "Wavesim: Connect Interfaces", chain_mod.connect,
              self.chain, ma, ia, mb, ib, self.swap.isChecked())
        self.refresh()

    def _node_renamed(self, item):
        if self._filling or item.column() != 0:
            return
        old = item.data(QtCore.Qt.UserRole)
        new = item.text()
        if old and new != old:
            _edit(self.chain, "Wavesim: Rename Node", chain_mod.rename_node,
                  self.chain, old, new)
            QtCore.QTimer.singleShot(0, self.refresh)

    def _remove_node(self):
        row = self.node_table.currentRow()
        nodes = chain_mod.wiring(self.chain)
        if row < 0 or row >= len(nodes):
            return

        def drop():
            for term in list(nodes[row]["terminals"]):
                chain_mod.detach(self.chain, term)

        _edit(self.chain, "Wavesim: Remove Node", drop)
        self.refresh()

    def _add_element(self):
        kind = self.el_kind.currentText()
        names = {line.split()[0].upper() for line in self.chain.Elements or []
                 if line.split()}
        k = 1
        while "{}{}".format(kind, k) in names:
            k += 1
        line = "{}{} {} {} {}".format(
            kind, k, self.el_n1.currentText().strip(),
            self.el_n2.currentText().strip(), self.el_value.text().strip())
        _edit(self.chain, "Wavesim: Add Chain Element", chain_mod.add_element,
              self.chain, line)
        self.el_value.clear()
        self.refresh()

    def _remove_element(self):
        row = self.element_list.currentRow()
        lines = list(self.chain.Elements or [])
        if row < 0 or row >= len(lines):
            return

        def drop():
            del lines[row]
            self.chain.Elements = lines

        _edit(self.chain, "Wavesim: Remove Chain Element", drop)
        self.refresh()

    # -- Circuit ----------------------------------------------------------- #

    def _build_circuit(self):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QFormLayout(page)
        self.source = QtWidgets.QComboBox()
        self.source.addItems(chain_mod.SOURCES)
        self.source.currentTextChanged.connect(self._source_changed)
        lay.addRow("Circuit:", self.source)
        frow = QtWidgets.QHBoxLayout()
        self.netfile = QtWidgets.QLineEdit()
        self.netfile.editingFinished.connect(self._file_changed)
        browse = QtWidgets.QPushButton("Browse...")
        browse.clicked.connect(self._browse_file)
        frow.addWidget(self.netfile)
        frow.addWidget(browse)
        lay.addRow("File:", frow)
        self.port_table = QtWidgets.QTableWidget(0, 3)
        self.port_table.setHorizontalHeaderLabels(
            ["Interface", "+ node", "- node"])
        self.port_table.horizontalHeader().setStretchLastSection(True)
        self.port_table.itemChanged.connect(self._port_node_changed)
        lay.addRow("Interface nodes:", self.port_table)
        template = QtWidgets.QPushButton("Export template netlist...")
        template.clicked.connect(self._export_template)
        lay.addRow("", template)
        self.preview = QtWidgets.QPlainTextEdit()
        self.preview.setReadOnly(True)
        lay.addRow("Netlist:", self.preview)
        self.circuit_msgs = QtWidgets.QLabel("")
        self.circuit_msgs.setWordWrap(True)
        lay.addRow("", self.circuit_msgs)
        self.tabs.addTab(page, "Circuit")

    def _source_changed(self, text):
        if self._filling:
            return

        def apply():
            self.chain.CircuitSource = text

        _edit(self.chain, "Wavesim: Chain Circuit Source", apply)
        self.refresh()

    def _file_changed(self):
        if self._filling:
            return
        path = self.netfile.text().strip()

        def apply():
            self.chain.NetlistFile = path

        _edit(self.chain, "Wavesim: Chain Netlist File", apply)
        self.refresh()

    def _browse_file(self):
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.form, "Select the circuit netlist",
            os.path.dirname(self.netfile.text()) or os.path.expanduser("~"),
            "SPICE netlist (*.cir *.net *.sp *.spice *.txt);;All files (*)")
        if chosen:
            self.netfile.setText(chosen)
            self._file_changed()

    def _port_node_changed(self, item):
        if self._filling or item.column() == 0:
            return
        row = item.row()
        ports = chain_mod.port_nodes(self.chain)
        if row >= len(ports):
            return
        member, name = ports[row][0], ports[row][1]
        plus = self.port_table.item(row, 1).text()
        minus = self.port_table.item(row, 2).text()
        _edit(self.chain, "Wavesim: Interface Nodes", chain_mod.set_port_nodes,
              self.chain, member, name, plus, minus)
        QtCore.QTimer.singleShot(0, self.refresh)

    def _export_template(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.form, "Export a circuit template", os.path.expanduser("~"),
            "SPICE netlist (*.cir)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(chain_mod.template_text(self.chain))

    # -- Run --------------------------------------------------------------- #

    def _build_run(self):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QFormLayout(page)
        self.max_time = QtWidgets.QDoubleSpinBox()
        self.max_time.setRange(0.0, 1.0e9)
        self.max_time.setDecimals(4)
        self.max_time.setSuffix(" ns")
        self.max_time.setToolTip("0 = the longest of the members' own Max Time")
        self.max_time.editingFinished.connect(self._run_settings_changed)
        lay.addRow("Simulated time:", self.max_time)
        self.save_nodes = QtWidgets.QLineEdit()
        self.save_nodes.setPlaceholderText("node names, comma separated")
        self.save_nodes.editingFinished.connect(self._run_settings_changed)
        lay.addRow("Record node voltages:", self.save_nodes)
        lay.addRow("Circuit solver:", QtWidgets.QLabel(
            "Built-in linear (wires, R, L, C)"))
        validate = QtWidgets.QPushButton("Validate")
        validate.clicked.connect(self._rescan)
        lay.addRow("", validate)
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        lay.addRow("Report:", self.report)
        self.tabs.addTab(page, "Run")

    def _run_settings_changed(self):
        if self._filling:
            return
        nodes = [n.strip() for n in self.save_nodes.text().split(",")
                 if n.strip()]
        seconds = self.max_time.value() * 1.0e-9

        def apply():
            self.chain.MaxTime = seconds
            self.chain.SaveNodes = nodes

        _edit(self.chain, "Wavesim: Chain Run Settings", apply)

    # -- refresh ----------------------------------------------------------- #

    _filling = False
    _report = None

    def refresh(self, keep_report=False):
        """Rebuild every tab from the document."""
        self._filling = True
        try:
            self._fill_members()
            self._fill_wiring()
            self._fill_circuit()
            self.max_time.setValue(float(self.chain.MaxTime or 0.0) * 1.0e9)
            self.save_nodes.setText(", ".join(self.chain.SaveNodes or []))
            if keep_report and self._report is not None:
                self.report.setPlainText(_format_report(self._report))
        finally:
            self._filling = False

    def _fill_members(self):
        report = {r["member"]: r for r in
                  (self._report or {}).get("members", [])}
        mems = chain_mod.members(self.chain)
        self.member_table.setRowCount(len(mems))
        for row, member in enumerate(mems):
            info = report.get(member.Label, {})
            dt = info.get("dt_s")
            cells = info.get("cells")
            values = [member.Label,
                      ", ".join(n for n, _k in chain_mod.member_interfaces(member)),
                      "{:,}".format(cells) if cells else "",
                      "{:.4g}".format(dt * 1e12) if dt else "",
                      str(member.Status or "")]
            for col, text in enumerate(values):
                item = QtWidgets.QTableWidgetItem(text)
                if col == 0:
                    item.setToolTip(chain_mod.member_path(member))
                self.member_table.setItem(row, col, item)
        if self._report:
            r = self._report
            self.member_footer.setText(
                "Total {:,} cells (~{} MB); shared dt {}; {} steps; rough "
                "run time {}.".format(
                    r["total_cells"], r["memory_MB"],
                    "{:.4g} ps".format(r["dt_s"] * 1e12) if r["dt_s"] else "?",
                    r["steps"] or "?",
                    "{:.0f} s".format(r["runtime_s"]) if r["runtime_s"]
                    else "?"))
        else:
            self.member_footer.setText("Press 'Re-read all' (or Validate) for "
                                       "cells, time steps and the run estimate.")

    def _fill_wiring(self):
        ifaces = self._interfaces()
        labels = ["{}.{}".format(m.Label, name) for m, name in ifaces]
        for combo in (self.iface_a, self.iface_b):
            current = combo.currentText()
            combo.clear()
            combo.addItems(labels)
            if current in labels:
                combo.setCurrentText(current)
        if self.iface_b.count() > 1 and self.iface_b.currentIndex() == 0:
            self.iface_b.setCurrentIndex(1)

        nodes = chain_mod.wiring(self.chain)
        self.node_table.setRowCount(len(nodes))
        for row, node in enumerate(nodes):
            item = QtWidgets.QTableWidgetItem(node["node"])
            item.setData(QtCore.Qt.UserRole, node["node"])
            self.node_table.setItem(row, 0, item)
            terms = QtWidgets.QTableWidgetItem(", ".join(
                chain_mod.terminal_label(self.chain, t)
                for t in node["terminals"]))
            terms.setFlags(terms.flags() & ~QtCore.Qt.ItemIsEditable)
            self.node_table.setItem(row, 1, terms)

        names = [n["node"] for n in nodes] + ["0"]
        for combo in (self.el_n1, self.el_n2):
            current = combo.currentText()
            combo.clear()
            combo.addItems(names)
            combo.setCurrentText(current or (names[0] if names else ""))
        self.element_list.clear()
        self.element_list.addItems([str(l) for l in self.chain.Elements or []])

        unwired = ["{}.{}{}".format(m.Label, name, sign)
                   for m, name, _k in chain_mod.terminals(self.chain)
                   for sign in (chain_mod.PLUS, chain_mod.MINUS)
                   if chain_mod.node_of(self.chain, [m.Name, name, sign]) is None]
        self.unwired.setText(
            "Not wired yet (a run needs every terminal on a node): "
            + ", ".join(unwired) if unwired else "Every terminal is wired.")

    def _fill_circuit(self):
        source = str(self.chain.CircuitSource)
        self.source.setCurrentText(source)
        self.netfile.setText(str(self.chain.NetlistFile or ""))
        self.netfile.setEnabled(source != chain_mod.SOURCE_WIRING)
        user = source == chain_mod.SOURCE_FILE
        ports = chain_mod.port_nodes(self.chain)
        self.port_table.setRowCount(len(ports))
        for row, (member, name, plus, minus) in enumerate(ports):
            for col, text in enumerate(("{}.{}".format(member.Label, name),
                                        plus, minus)):
                item = QtWidgets.QTableWidgetItem(text)
                if col == 0 or not user:
                    item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                self.port_table.setItem(row, col, item)
        msgs = []
        try:
            text = chain_mod.netlist_text(self.chain)
            net = chain_mod.parsed_netlist(self.chain)
            msgs += [str(p) for p in net.problems]
            msgs += ["line {}: '{}' needs the SPICE backend (not available "
                     "yet)".format(u.line, u.text.strip())
                     for u in net.unsupported]
        except chain_mod.ChainError as exc:
            text = ""
            msgs.append(str(exc))
        self.preview.setPlainText(text)
        self.circuit_msgs.setText("\n".join(msgs) if msgs
                                  else "The built-in solver reads this "
                                       "circuit.")

    # -- task panel protocol ------------------------------------------------ #

    def getStandardButtons(self):
        return int(QtWidgets.QDialogButtonBox.Close)

    def reject(self):
        Gui.Control.closeDialog()
        return True

    def accept(self):
        Gui.Control.closeDialog()
        return True


def _format_report(report):
    lines = []
    if report["errors"]:
        lines.append("Errors (the chain cannot run):")
        lines += ["  - " + e for e in report["errors"]]
    if report["warnings"]:
        lines.append("Warnings:")
        lines += ["  - " + w for w in report["warnings"]]
    if not lines:
        lines.append("Ready to run.")
    lines.append("")
    lines.append("Total cells: {:,} (~{} MB)".format(report["total_cells"],
                                                    report["memory_MB"]))
    if report["dt_s"]:
        lines.append("Shared time step: {:.4g} ps; {} steps over {:.4g} ns"
                     .format(report["dt_s"] * 1e12, report["steps"],
                             report["max_time_s"] * 1e9))
    if report["runtime_s"]:
        lines.append("Rough run time: {:.0f} s (assumes the default "
                     "throughput)".format(report["runtime_s"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def _active_chain():
    return chain_mod.find_chain(FreeCAD.ActiveDocument)


class CommandNewChain(object):
    def GetResources(self):
        return {"Pixmap": chain_mod._CHAIN_NEW_ICON,
                "MenuText": "New Chain",
                "ToolTip": "Create a chain document: several simulation "
                "documents run together, joined at their chain-interface "
                "ports through a circuit"}

    def Activated(self):
        doc = FreeCAD.newDocument("Chain")
        doc.openTransaction("Wavesim: New Chain")
        chain = chain_mod.create_chain(doc)
        doc.commitTransaction()
        doc.recompute()
        chain_mod.open_panel(chain)

    def IsActive(self):
        return True


class CommandAddChainMember(object):
    def GetResources(self):
        return {"Pixmap": chain_mod._MEMBER_ICON,
                "MenuText": "Add Chain Member",
                "ToolTip": "Add simulation documents (.FCStd) to the chain"}

    def Activated(self):
        chain = _active_chain()
        start = os.path.dirname(str(chain.Document.FileName or "")) \
            or os.path.expanduser("~")
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            Gui.getMainWindow(), "Add simulation documents to the chain",
            start, "FreeCAD documents (*.FCStd)")
        for path in paths:
            _edit(chain, "Wavesim: Add Chain Member", chain_mod.add_member,
                  chain, path)

    def IsActive(self):
        return _active_chain() is not None


class CommandEditChain(object):
    def GetResources(self):
        return {"Pixmap": chain_mod._CHAIN_ICON,
                "MenuText": "Edit Chain",
                "ToolTip": "Members, wiring, circuit and run settings of the "
                "chain"}

    def Activated(self):
        chain_mod.open_panel(_active_chain())

    def IsActive(self):
        return _active_chain() is not None


class CommandRunChain(object):
    def GetResources(self):
        return {"Pixmap": chain_mod._CHAIN_RUN_ICON,
                "MenuText": "Run Chain",
                "ToolTip": "Voxelise every member and run them together, "
                "joined by the chain's circuit"}

    def Activated(self):
        from wavesim_workbench import run as run_mod
        from wavesim_workbench import settings
        from wavesim_workbench import voxelize as vox_mod

        chain = _active_chain()
        parent = Gui.getMainWindow()
        report = chain_mod.validate(chain)
        if not report["ok"]:
            QtWidgets.QMessageBox.warning(parent, _TITLE, _format_report(report))
            return
        workdir = chain_mod.chain_workdir(chain)
        if chain_mod.existing_artefacts(workdir) and \
                QtWidgets.QMessageBox.question(
                    parent, _TITLE,
                    "The chain's previous results in\n\n{}\n\nwill be "
                    "replaced. Continue?".format(workdir)) \
                != QtWidgets.QMessageBox.Yes:
            return

        dialog, callback = run_mod.voxelization_progress(
            parent, _TITLE, "Voxelizing members...")

        def progress(index, count, label, done, total):
            dialog.setLabelText("Member {}/{}: {}".format(index + 1, count,
                                                          label))
            return callback(done, total)

        try:
            workdir, _spec = chain_mod.export_job(chain, workdir, progress)
        except vox_mod.VoxelizationCancelled:
            dialog.close()
            FreeCAD.Console.PrintWarning("Wavesim: chain run cancelled.\n")
            return
        except (chain_mod.ChainError, vox_mod.GridRequiredError) as exc:
            dialog.close()
            QtWidgets.QMessageBox.warning(parent, _TITLE, str(exc))
            return
        dialog.close()

        doc_name = chain.Document.Name

        def on_done(summary):
            doc = FreeCAD.listDocuments().get(doc_name)
            if doc is None:
                FreeCAD.Console.PrintWarning(
                    "Wavesim: the chain document was closed during the run; "
                    "its results are in {}\n".format(workdir))
                return
            found = chain_mod.find_chain(doc)
            if found is not None:
                loaded = chain_mod.load_results(found, workdir)
                FreeCAD.Console.PrintMessage(
                    "Wavesim: chain results loaded{}.\n".format(
                        " (and into {})".format(", ".join(loaded["members"]))
                        if loaded["members"] else ""))

        if settings.get_run_window() == "console" \
                and run_mod.console_runs_supported():
            run_mod.start_console_run(workdir, on_done, parent=parent,
                                      title="Wavesim - {}".format(
                                          chain.Document.Label),
                                      chain=True)
            return
        summary = run_mod.run_job(workdir, max(1, report["steps"] or 1),
                                  parent=parent,
                                  message="Running the chain...", chain=True)
        if summary is not None:
            on_done(summary)

    def IsActive(self):
        chain = _active_chain()
        if chain is None:
            return False
        from wavesim_workbench import run as run_mod
        return not run_mod.console_run_active(chain_mod.chain_workdir(chain))


class CommandLoadChainResults(object):
    def GetResources(self):
        return {"Pixmap": chain_mod._CHAIN_ICON,
                "MenuText": "Load Chain Results",
                "ToolTip": "Load the last chain run's results into the chain "
                "document, and into each member document that is open"}

    def Activated(self):
        chain = _active_chain()
        try:
            chain_mod.load_results(chain)
        except chain_mod.ChainError as exc:
            _err(Gui.getMainWindow(), str(exc))

    def IsActive(self):
        chain = _active_chain()
        return chain is not None and os.path.isfile(os.path.join(
            chain_mod.chain_workdir(chain), "summary.json"))


Gui.addCommand("Wavesim_NewChain", CommandNewChain())
Gui.addCommand("Wavesim_AddChainMember", CommandAddChainMember())
Gui.addCommand("Wavesim_EditChain", CommandEditChain())
Gui.addCommand("Wavesim_RunChain", CommandRunChain())
Gui.addCommand("Wavesim_LoadChainResults", CommandLoadChainResults())
