import unittest
from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ("requirements.txt", "requirements-ml.txt", "requirements-dev.txt")


class DependencyTests(unittest.TestCase):
    def test_declared_dependencies_are_installed_at_pinned_versions(self):
        names = set()
        for filename in REQUIREMENTS:
            for line in (ROOT / filename).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("-r "):
                    self.assertIn(line[3:], REQUIREMENTS)
                    continue
                requirement = Requirement(line)
                self.assertTrue(str(requirement.specifier).startswith("=="))
                if requirement.marker is not None and not requirement.marker.evaluate():
                    continue
                with self.subTest(package=requirement.name):
                    self.assertIn(version(requirement.name), requirement.specifier)
                    names.add(requirement.name)
        self.assertTrue(
            {
                "tensorflow",
                "keras",
                "xgboost-cpu",
                "altair",
                "vl-convert-python",
                "pypdf",
                "streamlit",
            }
            <= names
        )
