"""Standalone ``media-contract`` distribution (ticket #55).

The real pip install from a git ref is a documented manual check (see
``inference_lab/media_contract/README.md``); these tests pin what makes it work:
stdlib-only source, build metadata that ships only ``media_contract``, and a
package version kept in step with ``contract_version``.
"""
import ast
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest

from inference_lab import media_contract
from inference_lab.media_contract import version

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "inference_lab"
PACKAGE = PROJECT / "media_contract"
PYPROJECT = PROJECT / "pyproject.toml"
README = PACKAGE / "README.md"


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text())


class MediaContractPackageSourceTests(unittest.TestCase):
    def test_imports_are_stdlib_or_relative_only(self):
        for path in sorted(PACKAGE.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    if node.level:
                        self.assertEqual(node.level, 1, f"{path.name} reaches outside the package")
                        continue
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    top = name.split(".")[0]
                    self.assertTrue(top == "__future__" or top in sys.stdlib_module_names,
                                    f"{path.name} imports non-stdlib module {name!r}")

    def test_package_is_flat(self):
        # Only `packages = ["media_contract"]` is built, so a subpackage would be silently dropped.
        subdirs = [p.name for p in PACKAGE.iterdir() if p.is_dir() and p.name != "__pycache__"]
        self.assertEqual(subdirs, [])

    def test_imports_as_top_level_media_contract_without_inference_lab(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(PACKAGE, Path(tmp) / "media_contract", ignore=shutil.ignore_patterns("__pycache__"))
            # -I: no cwd, script dir, PYTHONPATH or user site, so only the copy is importable.
            script = (
                f"import sys; sys.path.insert(0, {tmp!r})\n"
                "import media_contract as m\n"
                "assert not any(k == 'inference_lab' or k.startswith('inference_lab.') for k in sys.modules)\n"
                "c = m.FakeMediaClient()\n"
                "r = m.MediaGenerationRequest(request_id='r1', kind='t2v', config_id='c1', prompt='fox',"
                " width=480, height=832, frames=124, seed=7)\n"
                "o = c.submit(r).wait(timeout=1)\n"
                "assert isinstance(o, m.MediaGenerationResult), o\n"
                "assert c.fetch_asset(o.output.asset_id) == m.fake_mp4_bytes(r)\n"
                "assert isinstance(m.HttpMediaClient('http://127.0.0.1:9'), m.MediaClient)\n"
                "print(m.__version__, m.CONTRACT_VERSION)\n"
            )
            done = subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=tmp,
                                  capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), [version.PACKAGE_VERSION, str(version.CONTRACT_VERSION)])


class MediaContractBuildMetadataTests(unittest.TestCase):
    def test_build_ships_only_the_contract_with_no_dependencies(self):
        data = _pyproject()
        self.assertEqual(data["build-system"]["build-backend"], "setuptools.build_meta")
        self.assertEqual(data["project"]["name"], "media-contract")
        self.assertEqual(data["project"]["dependencies"], [])
        self.assertEqual(data["tool"]["setuptools"]["packages"], ["media_contract"])
        self.assertNotIn("package-dir", data["tool"]["setuptools"])
        self.assertEqual((PROJECT / data["project"]["readme"]).resolve(), README.resolve())

    def test_version_is_single_sourced_from_version_module(self):
        data = _pyproject()
        self.assertEqual(data["project"]["dynamic"], ["version"])
        self.assertNotIn("version", data["project"])
        self.assertEqual(data["tool"]["setuptools"]["dynamic"]["version"],
                         {"attr": "media_contract.version.PACKAGE_VERSION"})
        # setuptools reads the attr statically, so it must be a plain string literal.
        tree = ast.parse((PACKAGE / "version.py").read_text())
        literals = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
                    for t in n.targets if isinstance(t, ast.Name) and isinstance(n.value, ast.Constant)}
        self.assertEqual(literals["PACKAGE_VERSION"], version.PACKAGE_VERSION)

    def test_package_major_equals_contract_version(self):
        self.assertRegex(version.PACKAGE_VERSION, r"^\d+\.\d+\.\d+$")
        self.assertEqual(int(version.PACKAGE_VERSION.split(".")[0]), version.CONTRACT_VERSION)
        self.assertEqual(media_contract.__version__, version.PACKAGE_VERSION)

    def test_readme_documents_version_with_contract_version(self):
        text = README.read_text()
        row = re.search(rf"^\|\s*{re.escape(version.PACKAGE_VERSION)}\s*\|\s*(\d+)\s*\|\s*$", text, re.M)
        self.assertIsNotNone(row, "README version table lacks the current PACKAGE_VERSION")
        self.assertEqual(int(row.group(1)), version.CONTRACT_VERSION)
        self.assertIn("#subdirectory=inference_lab", text)


if __name__ == "__main__":
    unittest.main()
