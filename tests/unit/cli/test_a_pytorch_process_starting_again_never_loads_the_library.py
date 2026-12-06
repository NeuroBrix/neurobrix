"""A PyTorch-engine process that starts again as a child (`process_restart.start_again` with `device_release.given_back`)
never loads nor calls the tensor library: only the Triton engine gives its devices back through it."""
import subprocess
import sys
import textwrap


def _run(side: str) -> str:
    code = textwrap.dedent(f"""
        import sys
        from neurobrix import branch_door, process_restart
        from neurobrix.cli.device_release import given_back
        branch_door._CHOSEN[0] = {side!r}
        process_restart._exec_replaces_the_process = lambda: False     # the path where the parent waits on its child
        process_restart.subprocess.run = lambda cmd, env=None: type("R", (), {{"returncode": 0}})()
        before = {{m for m in sys.modules if m == "nbxtensor" or m.startswith("nbxtensor.")}}
        try:
            process_restart.start_again([sys.executable, "-c", "pass"], release=given_back(RuntimeError("refused")))
        except SystemExit:
            pass
        print(sorted(m for m in sys.modules if (m == "nbxtensor" or m.startswith("nbxtensor.")) and m not in before))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_the_pytorch_path_through_the_restart_loads_no_library_module():
    # what the package import itself loads is not this path's (said apart); the restart adds no library module
    assert _run("pytorch") == "[]"


def test_a_pytorch_process_never_calls_the_library_even_where_it_is_loaded(monkeypatch):
    import types
    from neurobrix import branch_door
    from neurobrix.cli import device_release
    called = []
    fake = types.ModuleType("nbxtensor")
    fake.device = types.SimpleNamespace(count=lambda: 1, release_device_context=lambda i: called.append(i))
    monkeypatch.setitem(sys.modules, "nbxtensor", fake)
    monkeypatch.setitem(sys.modules, "nbxtensor.device", fake.device)
    monkeypatch.setattr(branch_door, "_CHOSEN", ["pytorch"])
    device_release.give_back(None)
    assert called == []
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    fake.device.release_device_context = lambda i: called.append(i) or types.SimpleNamespace(status="released")
    device_release.give_back(None)
    assert called == [0]
