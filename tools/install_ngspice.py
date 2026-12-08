# -*- coding: utf-8 -*-
"""Install the ngspice shared library for Wavesim's SPICE drive (Windows).

A port driven by an external SPICE circuit runs ngspice in lockstep with the
fields, through PySpice. Neither ships with Wavesim: PySpice goes into the
solver Python, and the ngspice shared library is downloaded here from the
official ngspice release on SourceForge, outside the repository. Run it under
the **solver Python**::

    <solver-python> tools\\install_ngspice.py [--version 47] [--dest DIR]
                                              [--set-settings]

It downloads ``ngspice-<version>_dll_64.7z``, checks it against the MD5 the
release feed publishes, unpacks it (Windows' own ``tar`` reads 7z), adds the
runtime DLLs the package leaves out from the full ``ngspice-<version>_64.7z``
build (also checked), and prints the path of ``ngspice.dll``. ``--set-settings``
also writes that path into every
``wavesim_settings.json`` it finds under ``%APPDATA%\\FreeCAD``, which is what
*Wavesim -> Settings -> ngspice.dll* sets. It finally reports whether PySpice
imports in this Python, and how to install it if not.

On Linux and macOS install the shared library from the package manager instead
(e.g. ``libngspice0`` on Debian/Ubuntu, ``brew install libngspice`` on macOS)
and point the setting at it.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

_FEED = "https://sourceforge.net/projects/ngspice/rss?path=/ng-spice-rework/{v}"
_FILE = "https://sourceforge.net/projects/ngspice/files/ng-spice-rework/{v}/{name}/download"
_DEFAULT_VERSION = "47"


def _fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "wavesim-installer"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _published_md5(version, name):
    """The MD5 the release feed lists for *name*, or None."""
    feed = _fetch(_FEED.format(v=version)).decode("utf-8", "replace")
    match = re.search(re.escape(name) + r'/download"[^>]*>\s*<media:hash algo="md5">'
                      r"([0-9a-f]{32})", feed)
    return match.group(1) if match else None


def _download_verified(version, name):
    """*name*'s bytes, checked against the release feed's MD5; None on failure."""
    print("Downloading", name, "...")
    data = _fetch(_FILE.format(v=version, name=name))
    expected = _published_md5(version, name)
    if expected is None:
        print("The release feed lists no checksum for {}; refusing to install "
              "an unverified download.".format(name))
        return None
    actual = hashlib.md5(data).hexdigest()
    if actual != expected:
        print("Checksum mismatch for {} (got {}, expected {}).".format(
            name, actual, expected))
        return None
    return data


def _settings_files():
    appdata = os.environ.get("APPDATA", "")
    return sorted(glob.glob(os.path.join(appdata, "FreeCAD", "*",
                                         "wavesim_settings.json")))


def _set_settings(dll):
    files = _settings_files()
    if not files:
        print("No wavesim_settings.json found under %APPDATA%\\FreeCAD; set "
              "Wavesim -> Settings -> ngspice.dll to the path above.")
    for path in files:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        data["ngspice_dll"] = dll
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        print("Set ngspice_dll in", path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default=_DEFAULT_VERSION,
                        help="ngspice release (default %(default)s)")
    parser.add_argument("--dest", default=None,
                        help="install folder (default %%LOCALAPPDATA%%\\ngspice\\<version>)")
    parser.add_argument("--set-settings", action="store_true",
                        help="write the DLL path into Wavesim's settings")
    args = parser.parse_args(argv)

    if os.name != "nt":
        print("This script installs the Windows build. On Linux/macOS install "
              "libngspice from the package manager and set Wavesim -> Settings "
              "-> ngspice.dll to the shared library.")
        return 1

    name = "ngspice-{}_dll_64.7z".format(args.version)
    dest = args.dest or os.path.join(os.environ["LOCALAPPDATA"], "ngspice",
                                     args.version)
    os.makedirs(dest, exist_ok=True)

    data = _download_verified(args.version, name)
    if data is None:
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, name)
        with open(archive, "wb") as handle:
            handle.write(data)
        subprocess.run(["tar", "-xf", archive, "-C", dest], check=True)

    found = glob.glob(os.path.join(dest, "**", "ngspice.dll"), recursive=True)
    if not found:
        print("ngspice.dll not found in", dest)
        return 1
    dll = os.path.abspath(found[0])

    # The DLL package leaves out runtime libraries ngspice.dll links against
    # (libsndfile and libsamplerate as of ngspice 47); the full Windows build
    # carries them in Spice64/bin. Without them the load fails with 0x7e.
    full = "ngspice-{}_64.7z".format(args.version)
    data = _download_verified(args.version, full)
    if data is None:
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, full)
        with open(archive, "wb") as handle:
            handle.write(data)
        # Directory entries come out with empty names, which tar reports and
        # skips; the files themselves are unaffected.
        subprocess.run(["tar", "-xf", archive, "-C", tmp, "Spice64/bin"],
                       stderr=subprocess.DEVNULL)
        for src in glob.glob(os.path.join(tmp, "Spice64", "bin", "*.dll")):
            target = os.path.join(os.path.dirname(dll), os.path.basename(src))
            if not os.path.exists(target):
                shutil.copy2(src, target)
                print("Added", os.path.basename(src))

    # spinit loads the XSPICE code models from the path the Windows build was
    # packaged at (C:/Spice64); point it at this install's own lib folder.
    root = os.path.dirname(os.path.dirname(dll))
    lib = os.path.join(root, "lib").replace("\\", "/")
    for spinit in glob.glob(os.path.join(root, "share", "ngspice", "scripts",
                                         "spinit")):
        with open(spinit, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        with open(spinit, "w", encoding="utf-8") as handle:
            handle.write(text.replace("C:/Spice64/lib", lib))

    print("ngspice.dll:", dll)
    if args.set_settings:
        _set_settings(dll)

    try:
        import PySpice  # noqa: F401
        print("PySpice is installed in", sys.executable)
    except ImportError:
        print("PySpice is missing. Install it into the solver Python:\n"
              '  "{}" -m pip install PySpice'.format(sys.executable))
    return 0


if __name__ == "__main__":
    sys.exit(main())
