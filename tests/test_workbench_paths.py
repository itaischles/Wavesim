import os
import sys
import tempfile
import unittest
from unittest import mock

from wavesim_workbench import paths


class WorkbenchPathsTests(unittest.TestCase):
    def test_paths_resolve_from_package_location(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(paths.__file__)))

        self.assertEqual(paths.WORKBENCH_DIR, root)
        self.assertEqual(paths.RESOURCES_DIR, os.path.join(root, "Resources"))
        self.assertEqual(paths.ICONS_DIR, os.path.join(root, "Resources", "icons"))
        self.assertEqual(paths.RUNNER_PATH, os.path.join(root, "solver", "runner.py"))
        self.assertEqual(
            paths.CONSOLE_RUNNER_PATH,
            os.path.join(root, "solver", "console_runner.py"),
        )
        self.assertTrue(os.path.isfile(paths.WORKBENCH_ICON))
        self.assertEqual(paths.SOLVER_DIR, os.path.join(root, "solver"))
        self.assertEqual(paths.bundled_solver_dir(), paths.SOLVER_DIR)

    def test_runner_falls_back_to_bundled_kernel(self):
        sys.path.insert(0, paths.SOLVER_DIR)
        try:
            import runner
        finally:
            sys.path.remove(paths.SOLVER_DIR)
        saved = list(sys.path)
        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                runner._ensure_solver_importable({})
            self.assertEqual(sys.path[0], paths.SOLVER_DIR)
            sys.path[:] = saved
            with tempfile.TemporaryDirectory() as explicit:
                runner._ensure_solver_importable({"solver_path": explicit})
                self.assertEqual(sys.path[0], explicit)
        finally:
            sys.path[:] = saved

    def test_root_resolution_is_independent_of_checkout_folder_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for checkout_name in ("wavesim", "Wavesim-dev"):
                with self.subTest(checkout_name=checkout_name):
                    root = os.path.join(temp_dir, "Mod", checkout_name)
                    package_file = os.path.join(root, "wavesim_workbench", "paths.py")
                    self.assertEqual(
                        paths._root_from_package_file(package_file),
                        os.path.abspath(root),
                    )

    def test_tools_resolve_repository_root(self):
        import ast

        tools_dir = os.path.join(paths.WORKBENCH_DIR, "tools")
        names = ("_HERE", "HERE", "_WB", "WB", "_WB_DIR")
        for name in sorted(os.listdir(tools_dir)):
            if not (name.startswith("check_") and name.endswith(".py")):
                continue
            with self.subTest(script=name):
                path = os.path.join(tools_dir, name)
                with open(path, encoding="utf-8") as source:
                    tree = ast.parse(source.read(), path)
                env = {"os": os, "__file__": path}
                roots = []
                inserted = False
                for node in tree.body:
                    if (isinstance(node, ast.Assign) and len(node.targets) == 1
                            and isinstance(node.targets[0], ast.Name)
                            and node.targets[0].id in names):
                        env[node.targets[0].id] = eval(
                            compile(ast.Expression(node.value), path, "eval"), env)
                        if node.targets[0].id in ("_WB", "WB", "_WB_DIR"):
                            roots.append(env[node.targets[0].id])
                    elif (not inserted and isinstance(node, ast.Expr)
                            and isinstance(node.value, ast.Call)
                            and ast.unparse(node.value.func) == "sys.path.insert"):
                        # The first insert is the repository root; check_spectrum's
                        # second one is the solver path.
                        inserted = True
                        roots.append(eval(compile(
                            ast.Expression(node.value.args[1]), path, "eval"), env))
                self.assertTrue(roots)
                for root in roots:
                    self.assertEqual(os.path.normcase(os.path.abspath(root)),
                                     os.path.normcase(paths.WORKBENCH_DIR))


if __name__ == "__main__":
    unittest.main()
