"""Red line 2: what a component runs beside its graph needs neither branch: with the PyTorch folder gone, a Triton run
still brings its latent to its decoder's space."""
import subprocess
import sys


def test_the_hooks_of_a_component_import_no_branch():
    code = ("import sys, neurobrix.core.components.base, neurobrix.core.runtime.resolution.latent_statistics, "
            "neurobrix.core.components.handlers.text_encoder_handler; "
            "print(sorted(m for m in sys.modules if m in ('torch', 'nbxtensor') or "
            "m.startswith(('neurobrix.pytorch', 'neurobrix.triton'))))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "[]", done.stdout + done.stderr
