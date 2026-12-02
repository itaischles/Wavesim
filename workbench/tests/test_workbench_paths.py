import os
import runpy
import sys
import tempfile
import unittest
from unittest import mock

from wavesim_gui import paths


class WorkbenchPathsTests(unittest.TestCase):
    def test_paths_resolve_from_package_location(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(paths.__file__)))

        self.assertEqual(paths.WORKBENCH_DIR, root)
        self.assertEqual(paths.RESOURCES_DIR, os.path.join(root, "Resources"))
        self.assertEqual(paths.ICONS_DIR, os.path.join(root, "Resources", "icons"))
        self.assertEqual(paths.RUNNER_PATH, os.path.join(root, "runner.py"))
        self.assertEqual(
            paths.CONSOLE_RUNNER_PATH,
            os.path.join(root, "console_runner.py"),
        )
        self.assertTrue(os.path.isfile(paths.WORKBENCH_ICON))
        self.assertEqual(paths.KERNEL_DIR, os.path.join(root, "kernel"))
        self.assertEqual(paths.bundled_kernel_dir(), paths.KERNEL_DIR)

    def test_runner_falls_back_to_bundled_kernel(self):
        sys.path.insert(0, paths.WORKBENCH_DIR)
        try:
            import runner
        finally:
            sys.path.remove(paths.WORKBENCH_DIR)
        saved = list(sys.path)
        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                runner._ensure_wavesim_importable({})
            self.assertEqual(sys.path[0], paths.KERNEL_DIR)
            sys.path[:] = saved
            with tempfile.TemporaryDirectory() as explicit:
                runner._ensure_wavesim_importable({"wavesim_path": explicit})
                self.assertEqual(sys.path[0], explicit)
        finally:
            sys.path[:] = saved

    def test_root_resolution_supports_old_and_new_checkout_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for checkout_name in ("wavesim-workbench", "wavesim"):
                with self.subTest(checkout_name=checkout_name):
                    root = os.path.join(temp_dir, "Mod", checkout_name)
                    package_file = os.path.join(root, "wavesim_gui", "paths.py")
                    self.assertEqual(
                        paths._root_from_package_file(package_file),
                        os.path.abspath(root),
                    )

    def test_legacy_tool_launchers_forward_to_relocated_scripts(self):
        root = paths.WORKBENCH_DIR
        legacy_dir = os.path.join(root, "tools")
        relocated_dir = os.path.join(root, "workbench", "tools")
        scripts = sorted(name for name in os.listdir(relocated_dir)
                         if name.startswith("check_") and name.endswith(".py"))
        self.assertTrue(scripts)
        self.assertEqual(
            scripts,
            sorted(name for name in os.listdir(legacy_dir)
                   if name.startswith("check_") and name.endswith(".py")),
        )
        for name in scripts:
            with self.subTest(script=name):
                launcher = os.path.join(legacy_dir, name)
                with open(launcher, encoding="utf-8") as source:
                    code = compile(source.read(), launcher, "exec")
                args = [launcher, "--example"]
                with mock.patch.object(runpy, "run_path") as run_path, \
                        mock.patch.object(sys, "argv", args):
                    exec(code, {"__file__": launcher, "__name__": "__main__"})
                    run_path.assert_called_once_with(
                        os.path.join(relocated_dir, name), run_name="__main__"
                    )
                    self.assertEqual(sys.argv, args)


if __name__ == "__main__":
    unittest.main()
