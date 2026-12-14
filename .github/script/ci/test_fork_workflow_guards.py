"""Regression tests for fork/main-push workflow guards in GitHub Actions."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import devkit_check as dc  # noqa: E402

REPO_ROOT = dc.REPO_ROOT
FORK_GUARD = "github.repository == 'ROCm/FastFlowLM' || vars.ENABLE_SELF_HOSTED_RUNNERS == 'true'"


class ForkWorkflowGuardsTest(unittest.TestCase):
    def test_devkit_xclbins_main_gated_for_forks(self):
        text = (REPO_ROOT / ".github/workflows/build-and-test.yml").read_text(encoding="utf-8")
        job = "\n".join(dc._jobs(text)["devkit-xclbins-main"])
        self.assertIn("github.event_name != 'pull_request'", job)
        self.assertIn(FORK_GUARD, job)
        self.assertIn("github.event_name != 'schedule'", job)
        self.assertIn("contains(format(',{0},', needs.changes.outputs.devkit-areas), ',xclbin,')", job)
        self.assertIn("'changed'", job)
        self.assertIn("github.event.before", job)

    def test_devkit_engines_main_gated_for_forks(self):
        text = (REPO_ROOT / ".github/workflows/build-and-test.yml").read_text(encoding="utf-8")
        job = "\n".join(dc._jobs(text)["devkit-engines-main"])
        self.assertIn("github.event_name != 'pull_request'", job)
        self.assertIn(FORK_GUARD, job)
        self.assertIn("github.event_name != 'schedule'", job)
        self.assertIn("contains(format(',{0},', needs.changes.outputs.devkit-areas), ',dll,')", job)

    def test_release_signing_jobs_gated_for_forks(self):
        text = (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        jobs = {k: "\n".join(v) for k, v in dc._jobs(text).items()}
        for name in ("sign-windows", "sign-msi", "sign-windows-hrx"):
            with self.subTest(job=name):
                self.assertIn(FORK_GUARD, jobs[name])

    def test_smolvla_package_gated_for_forks(self):
        text = (REPO_ROOT / ".github/workflows/smolvla-package.yml").read_text(encoding="utf-8")
        job = "\n".join(dc._jobs(text)["package"])
        self.assertIn(FORK_GUARD, job)

    def test_signing_test_gated_for_forks(self):
        text = (REPO_ROOT / ".github/workflows/signing-test.yml").read_text(encoding="utf-8")
        job = "\n".join(dc._jobs(text)["sign"])
        self.assertIn(FORK_GUARD, job)


if __name__ == "__main__":
    unittest.main()
