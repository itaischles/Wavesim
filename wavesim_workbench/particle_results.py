# -*- coding: utf-8 -*-
"""Results of a particle tracking run: the leaves under Results.

Built by :func:`add_results`, which :func:`wavesim_workbench.results.build_results`
calls when the run's summary has a ``particles`` entry. The electrostatic
solution and the snapshot planes of the same run are built by ``build_results``
itself, exactly as for an electrostatic run.

* **Trajectories** -- drawn in the 3D view, over the model, as lines coloured by
  kinetic energy; double-click for the energy along each trajectory with its
  colour scale. ``EnergyMin``/``EnergyMax`` on the leaf rescale the colours.
* **Collected current** -- what each electrode (or domain face) collects:
  current and beam power.
* **Space-charge iteration** -- how the emitted current and the beam's charge
  settled from one pass to the next.
* one leaf per **Particle Monitor** -- where the beam crosses the plane,
  coloured by energy, and its energy spectrum weighted by current.

Positions in results.npz are in the solver frame (metres from the domain's low
corner); the summary's ``origin_m`` turns them back into the model's world
millimetres, so the trajectories land on the geometry they were tracked through.
"""

import json
import os

import FreeCAD

from wavesim_workbench.paths import ICONS_DIR

try:
    import FreeCADGui as Gui
    _GUI_AVAILABLE = True
except ImportError:
    Gui = None
    _GUI_AVAILABLE = False

_TYPE_PROP = "WavesimType"
_RESULT_TYPE = "ParticleResult"

KIND_TRAJECTORIES = "particle_trajectories"
KIND_COLLECTED = "particle_collected"
KIND_ITERATION = "particle_iteration"
KIND_MONITOR = "particle_monitor"

_ICONS = {
    KIND_TRAJECTORIES: os.path.join(ICONS_DIR, "trajectories.svg"),
    KIND_COLLECTED: os.path.join(ICONS_DIR, "particle_hits.svg"),
    KIND_ITERATION: os.path.join(ICONS_DIR, "result.svg"),
    KIND_MONITOR: os.path.join(ICONS_DIR, "particle_monitor.svg"),
}
_COLORMAP = "turbo"


class ParticleResultObject:
    """``Proxy`` of a particle result leaf.

    ``ResultKind`` says what it shows, ``ResultsDir`` where its run's
    results.npz is, ``Summary`` the run's particle summary (JSON) and
    ``OriginMm`` the solver frame's zero in world mm.
    """

    def __init__(self, obj, kind):
        obj.Proxy = self
        obj.addProperty("App::PropertyString", _TYPE_PROP, "Wavesim", "")
        setattr(obj, _TYPE_PROP, _RESULT_TYPE)
        obj.setEditorMode(_TYPE_PROP, 1)
        obj.addProperty("App::PropertyString", "ResultKind", "Result",
                        "What this result shows")
        obj.ResultKind = kind
        obj.setEditorMode("ResultKind", 1)
        obj.addProperty("App::PropertyString", "ResultsDir", "Result",
                        "The run folder holding results.npz")
        obj.setEditorMode("ResultsDir", 1)
        obj.addProperty("App::PropertyString", "Summary", "Result",
                        "The run's particle summary")
        obj.setEditorMode("Summary", 2)
        obj.addProperty("App::PropertyVector", "OriginMm", "Result",
                        "World position (mm) of the solver frame's zero")
        obj.setEditorMode("OriginMm", 2)
        obj.addProperty("App::PropertyInteger", "MonitorIndex", "Result", "")
        obj.setEditorMode("MonitorIndex", 2)
        if kind == KIND_TRAJECTORIES:
            obj.addProperty("App::PropertyFloat", "EnergyMin", "Display",
                            "Kinetic energy (eV) at the bottom of the colour "
                            "scale")
            obj.addProperty("App::PropertyFloat", "EnergyMax", "Display",
                            "Kinetic energy (eV) at the top of the colour "
                            "scale")
            obj.addProperty("App::PropertyFloat", "LineWidth", "Display",
                            "Width of the drawn trajectories, in pixels")
            obj.LineWidth = 2.0

    def onDocumentRestored(self, obj):
        obj.Proxy = self

    def execute(self, obj):
        pass

    def dumps(self):
        return None

    def loads(self, state):
        return None

    __getstate__ = dumps
    __setstate__ = loads


def _summary(obj):
    try:
        return json.loads(str(obj.Summary) or "{}")
    except ValueError:
        return {}


def _load(obj, *keys):
    """The named arrays of the leaf's results.npz (``None`` where missing)."""
    import numpy as np

    path = os.path.join(str(obj.ResultsDir), "results.npz")
    try:
        with np.load(path) as data:
            return [data[k] if k in data.files else None for k in keys]
    except Exception:                                      # noqa: BLE001
        return [None] * len(keys)


def _world_mm(obj, x, y, z):
    o = obj.OriginMm
    return x * 1000.0 + o.x, y * 1000.0 + o.y, z * 1000.0 + o.z


def _fmt_si(value, unit):
    """``1.23 mA``-style formatting."""
    v = float(value)
    for scale, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""),
                          (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if abs(v) >= scale:
            return "{:.4g} {}{}".format(v / scale, prefix, unit)
    return "{:.3g} {}".format(v, unit)


def add_results(doc, grp, workdir, summary):
    """Add the particle leaves of a finished run to the Results group *grp*."""
    pt = summary.get("particles") or {}
    origin = summary.get("origin_m") or [0.0, 0.0, 0.0]
    origin_mm = FreeCAD.Vector(*(1000.0 * float(v) for v in origin))
    text = json.dumps(pt)

    def leaf(label, kind, index=0):
        obj = doc.addObject("App::FeaturePython", "ParticleResult")
        ParticleResultObject(obj, kind)
        obj.Label = label
        obj.ResultsDir = workdir
        obj.Summary = text
        obj.OriginMm = origin_mm
        obj.MonitorIndex = index
        grp.addObject(obj)
        return obj

    traj = leaf("Trajectories ({} shown of {})".format(
        pt.get("n_recorded", 0), pt.get("n_trajectories", 0)),
        KIND_TRAJECTORIES)
    import numpy as np
    (ekin,) = _load(traj, "traj_ekin")
    if ekin is not None and ekin.size:
        traj.EnergyMin = float(np.min(ekin))
        traj.EnergyMax = float(np.max(ekin))
    if _GUI_AVAILABLE and traj.ViewObject is not None:
        TrajectoryViewProvider(traj.ViewObject)

    leaves = [leaf("Collected current ({})".format(
        _fmt_si(pt.get("emitted_current", 0.0), "A")), KIND_COLLECTED)]
    if pt.get("space_charge"):
        leaves.append(leaf("Space-charge iteration ({}{})".format(
            pt.get("iterations", 0),
            "" if pt.get("converged") else ", not converged"),
            KIND_ITERATION))
    for i, meta in enumerate(pt.get("monitors") or []):
        leaves.append(leaf("{} ({})".format(
            meta.get("name", "Particle Monitor"),
            _fmt_si(meta.get("net_current", 0.0), "A")), KIND_MONITOR, i))
    if _GUI_AVAILABLE:
        for obj in leaves:
            if obj.ViewObject is not None:
                ParticleResultViewProvider(obj.ViewObject)
    return traj


if _GUI_AVAILABLE:

    from wavesim_workbench import visibility

    def _colors(values, lo, hi):
        """RGB tuples of *values* on the banded colour map, ``lo``..``hi``."""
        import numpy as np
        from wavesim_workbench import settings

        cmap = _cmap(settings.get_colormap_bands())
        span = hi - lo if hi > lo else 1.0
        t = np.clip((np.asarray(values, dtype=float) - lo) / span, 0.0, 1.0)
        return cmap(t)[:, :3]

    def _cmap(bands):
        import matplotlib

        try:
            return matplotlib.colormaps[_COLORMAP].resampled(int(bands))
        except AttributeError:                     # matplotlib < 3.6
            from matplotlib import cm
            return cm.get_cmap(_COLORMAP, int(bands))

    class TrajectoryViewProvider:
        """Draws the recorded trajectories as lines coloured by energy."""

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            from pivy import coin

            self.Object = vobj.Object
            root = coin.SoSeparator()
            light = coin.SoLightModel()
            light.model = coin.SoLightModel.BASE_COLOR
            root.addChild(light)
            self._style = coin.SoDrawStyle()
            root.addChild(self._style)
            binding = coin.SoMaterialBinding()
            binding.value = coin.SoMaterialBinding.PER_VERTEX_INDEXED
            root.addChild(binding)
            self._material = coin.SoMaterial()
            root.addChild(self._material)
            self._coords = coin.SoCoordinate3()
            root.addChild(self._coords)
            self._lines = coin.SoIndexedLineSet()
            root.addChild(self._lines)
            vobj.addDisplayMode(root, "Lines")
            self._rebuild()

        def _rebuild(self):
            import numpy as np

            obj = getattr(self, "Object", None)
            if obj is None:
                return
            self._style.lineWidth = float(getattr(obj, "LineWidth", 2.0))
            x, y, z, e, offsets = _load(obj, "traj_x", "traj_y", "traj_z",
                                        "traj_ekin", "traj_offsets")
            self._coords.point.setNum(0)
            self._lines.coordIndex.setNum(0)
            self._lines.materialIndex.setNum(0)
            self._material.diffuseColor.setNum(0)
            if x is None or offsets is None or x.size == 0:
                return
            wx, wy, wz = _world_mm(obj, x, y, z)
            pts = np.stack([wx, wy, wz], axis=1)
            self._coords.point.setValues(0, len(pts), pts.tolist())
            colors = _colors(e, float(obj.EnergyMin), float(obj.EnergyMax))
            self._material.diffuseColor.setValues(0, len(colors),
                                                  colors.tolist())
            index = []
            for k in range(offsets.size - 1):
                a, b = int(offsets[k]), int(offsets[k + 1])
                if b - a >= 2:
                    index.extend(range(a, b))
                    index.append(-1)
            self._lines.coordIndex.setValues(0, len(index), index)
            self._lines.materialIndex.setValues(0, len(index), index)

        def updateData(self, obj, prop):
            if prop in ("EnergyMin", "EnergyMax", "LineWidth", "ResultsDir"):
                self._rebuild()

        def getDisplayModes(self, vobj):
            return ["Lines"]

        def getDefaultDisplayMode(self):
            return "Lines"

        def setDisplayMode(self, mode):
            return mode

        def getIcon(self):
            return _ICONS[KIND_TRAJECTORIES]

        def setEdit(self, vobj, mode=0):
            open_result(vobj.Object)
            return True

        def doubleClicked(self, vobj):
            open_result(vobj.Object)
            return True

        def dumps(self):
            return None

        def loads(self, state):
            return None

        __getstate__ = dumps
        __setstate__ = loads

    class ParticleResultViewProvider(visibility.DisplayModeMixin):
        """Tree view provider of a plotted particle result."""

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            self.Object = vobj.Object
            self.attach_display_mode(vobj)

        def getIcon(self):
            kind = str(getattr(getattr(self, "Object", None), "ResultKind", ""))
            return _ICONS.get(kind, _ICONS[KIND_ITERATION])

        def setEdit(self, vobj, mode=0):
            open_result(vobj.Object)
            return True

        def doubleClicked(self, vobj):
            open_result(vobj.Object)
            return True

        def dumps(self):
            return None

        def loads(self, state):
            return None

        __getstate__ = dumps
        __setstate__ = loads

    # ----------------------------------------------------------------- #
    # Plot windows
    # ----------------------------------------------------------------- #

    _WINDOWS = []

    def _window(title, obj):
        from wavesim_workbench import results as results_mod

        made = results_mod._make_window(title, obj)
        if made is None:
            return None
        _WINDOWS[:] = [w for w in _WINDOWS if w.isVisible()]
        _WINDOWS.append(made[0])
        return made

    def open_result(obj):
        kind = str(getattr(obj, "ResultKind", ""))
        plot = {KIND_TRAJECTORIES: _plot_trajectories,
                KIND_COLLECTED: _plot_collected,
                KIND_ITERATION: _plot_iteration,
                KIND_MONITOR: _plot_monitor}.get(kind)
        if plot is None:
            return
        try:
            plot(obj)
        except Exception as exc:                           # noqa: BLE001
            FreeCAD.Console.PrintError(
                "Wavesim: could not plot {} ({}: {})\n".format(
                    obj.Label, type(exc).__name__, exc))

    def _plot_trajectories(obj):
        import numpy as np
        from matplotlib.collections import LineCollection

        made = _window("Trajectories - " + obj.Label, obj)
        if made is None:
            return
        dialog, figure, _layout = made
        x, y, z, e, t, offsets = _load(obj, "traj_x", "traj_y", "traj_z",
                                       "traj_ekin", "traj_t", "traj_offsets")
        ax_path = figure.add_subplot(1, 2, 1)
        ax_e = figure.add_subplot(1, 2, 2)
        wx, wy, wz = _world_mm(obj, x, y, z)
        lo, hi = float(obj.EnergyMin), float(obj.EnergyMax)
        from wavesim_workbench import settings
        cmap = _cmap(settings.get_colormap_bands())
        # Side view: the two axes the beam spreads most along.
        spans = [np.ptp(c) for c in (wx, wy, wz)]
        a, b = sorted(np.argsort(spans)[-2:])
        coords = (wx, wy, wz)
        segs, vals, curves = [], [], []
        for k in range(offsets.size - 1):
            s = slice(int(offsets[k]), int(offsets[k + 1]))
            p = np.stack([coords[a][s], coords[b][s]], axis=1)
            if len(p) >= 2:
                segs.extend(np.stack([p[:-1], p[1:]], axis=1))
                vals.extend(0.5 * (e[s][:-1] + e[s][1:]))
            dist = np.concatenate([[0.0], np.cumsum(np.sqrt(
                np.diff(wx[s]) ** 2 + np.diff(wy[s]) ** 2
                + np.diff(wz[s]) ** 2))])
            curves.append((dist, e[s]))
        lc = LineCollection(segs, cmap=cmap, linewidths=1.0)
        lc.set_array(np.asarray(vals))
        lc.set_clim(lo, hi if hi > lo else lo + 1.0)
        ax_path.add_collection(lc)
        ax_path.autoscale()
        ax_path.set_aspect("equal", adjustable="datalim")
        ax_path.set_xlabel("{} (mm)".format("xyz"[a]))
        ax_path.set_ylabel("{} (mm)".format("xyz"[b]))
        ax_path.set_title("Trajectories")
        figure.colorbar(lc, ax=ax_path, label="Kinetic energy (eV)")
        for dist, energy in curves:
            ax_e.plot(dist, energy, lw=0.7, alpha=0.6)
        ax_e.set_xlabel("Path length (mm)")
        ax_e.set_ylabel("Kinetic energy (eV)")
        ax_e.set_title("Energy along each trajectory")
        ax_e.grid(True, alpha=0.3)
        dialog.resize(1000, 480)
        dialog._canvas.draw()
        dialog.show()

    def _plot_collected(obj):
        pt = _summary(obj)
        made = _window("Collected current - " + obj.Label, obj)
        if made is None:
            return
        dialog, figure, _layout = made
        current = pt.get("current_by_target") or {}
        power = pt.get("power_by_target") or {}
        names = sorted(current, key=lambda n: -abs(current[n]))
        if pt.get("unfinished_current"):
            current = dict(current, **{"(unfinished)": pt["unfinished_current"]})
            names.append("(unfinished)")
        ax_i = figure.add_subplot(1, 2, 1)
        ax_p = figure.add_subplot(1, 2, 2)
        bars = ax_i.bar(names, [current[n] for n in names], color="#4fb9a5")
        ax_i.bar_label(bars, labels=[_fmt_si(current[n], "A") for n in names])
        ax_i.set_ylabel("Current (A)")
        ax_i.set_title("Emitted {}".format(
            _fmt_si(pt.get("emitted_current", 0.0), "A")))
        bars = ax_p.bar(names, [power.get(n, 0.0) for n in names],
                        color="#e0912f")
        ax_p.bar_label(bars, labels=[_fmt_si(power.get(n, 0.0), "W")
                                     for n in names])
        ax_p.set_ylabel("Beam power (W)")
        ax_p.set_title("Power deposited")
        for ax in (ax_i, ax_p):
            ax.tick_params(axis="x", rotation=30)
            ax.grid(True, axis="y", alpha=0.3)
        dialog.resize(900, 460)
        dialog._canvas.draw()
        dialog.show()

    def _plot_iteration(obj):
        pt = _summary(obj)
        history = pt.get("history") or []
        made = _window("Space-charge iteration - " + obj.Label, obj)
        if made is None:
            return
        dialog, figure, _layout = made
        it = [h["iteration"] for h in history]
        ax_i = figure.add_subplot(1, 2, 1)
        ax_i.plot(it, [h["emitted_current"] for h in history], "o-",
                  color="#2b6cb0")
        ax_i.set_xlabel("Iteration")
        ax_i.set_ylabel("Emitted current (A)")
        ax_i.grid(True, alpha=0.3)
        ax_c = figure.add_subplot(1, 2, 2)
        changes = [(h["iteration"], h["charge_change"]) for h in history
                   if h["charge_change"] not in (None, float("inf"))
                   and h["charge_change"] < 1e300]
        if changes:
            ax_c.semilogy(*zip(*changes), "o-", color="#c4472c",
                          label="charge")
        ax_c.set_xlabel("Iteration")
        ax_c.set_ylabel("Relative change")
        ax_c.set_title("Converged" if pt.get("converged") else "Not converged")
        ax_c.grid(True, which="both", alpha=0.3)
        dialog.resize(900, 420)
        dialog._canvas.draw()
        dialog.show()

    def _plot_monitor(obj):
        import numpy as np

        pt = _summary(obj)
        i = int(obj.MonitorIndex)
        meta = (pt.get("monitors") or [{}])[i]
        made = _window("{} - crossings".format(meta.get("name", "Monitor")), obj)
        if made is None:
            return
        dialog, figure, _layout = made
        x, y, z, w, e = _load(obj, *("pmon_{}_{}".format(i, k) for k in
                                     ("x", "y", "z", "weight", "ekin_eV")))
        ax_map = figure.add_subplot(1, 2, 1)
        ax_spec = figure.add_subplot(1, 2, 2)
        if x is None or x.size == 0:
            ax_map.text(0.5, 0.5, "No particle crossed this plane",
                        ha="center", va="center", transform=ax_map.transAxes)
        else:
            wx, wy, wz = _world_mm(obj, x, y, z)
            n = np.asarray(meta.get("normal") or [0, 0, 1], dtype=float)
            u = np.cross(n, [1.0, 0.0, 0.0])
            if np.linalg.norm(u) < 1e-6:
                u = np.cross(n, [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            p = np.stack([wx, wy, wz], axis=1)
            from wavesim_workbench import settings
            sc = ax_map.scatter(p @ u, p @ v, c=e, s=12,
                                cmap=_cmap(settings.get_colormap_bands()))
            figure.colorbar(sc, ax=ax_map, label="Kinetic energy (eV)")
            ax_map.set_aspect("equal", adjustable="datalim")
            ax_map.set_xlabel("u (mm)")
            ax_map.set_ylabel("v (mm)")
            ax_map.set_title("Where the beam crosses")
            weights = np.abs(w)
            bins = max(10, min(60, x.size // 3))
            ax_spec.hist(e, bins=bins, weights=weights, color="#4fb9a5",
                         edgecolor="#12695a")
            ax_spec.set_xlabel("Kinetic energy (eV)")
            ax_spec.set_ylabel("Current (A)")
            ax_spec.set_title("Net {}, mean {:.4g} eV".format(
                _fmt_si(meta.get("net_current", 0.0), "A"),
                float(meta.get("mean_ekin_eV", 0.0))))
            ax_spec.grid(True, alpha=0.3)
        dialog.resize(1000, 460)
        dialog._canvas.draw()
        dialog.show()
