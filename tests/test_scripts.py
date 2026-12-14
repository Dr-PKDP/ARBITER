"""Guards against regressions we have already hit on the real server."""
from pathlib import Path

SMOKE = (Path(__file__).resolve().parent.parent / "scripts" / "03_vllm_smoke.sh").read_text()


def test_smoke_script_puts_llm_env_on_path_before_launch():
    """FlashInfer's JIT needs ninja. Missing this caused 'FileNotFoundError: ninja' on the server."""
    i_path = SMOKE.index('export PATH="$ARBI_ROOT/envs/llm/bin:$PATH"')
    assert i_path < SMOKE.index("vllm\" serve")


def test_smoke_script_fails_fast_without_ninja():
    assert "command -v ninja" in SMOKE and "exit 1" in SMOKE[SMOKE.index("command -v ninja"):][:300]


def test_smoke_script_caps_concurrent_sequences():
    """Hybrid (Mamba) models need one cache block per sequence; the default of 1024 exceeded 580."""
    assert "--max-num-seqs" in SMOKE


def test_smoke_script_accepts_per_model_vllm_flags():
    """Needed to set --reasoning-parser per model so thinking is separated from the final answer."""
    assert "${SMOKE_EXTRA_ARGS:-}" in SMOKE


def test_smoke_script_prints_end_of_answer():
    """The first run showed only the start of two models' replies, which was their thinking."""
    assert "ANSWER END" in SMOKE


import subprocess


def _run08(*args):
    return subprocess.run(["bash", str(Path(__file__).resolve().parent.parent / "scripts" / "08_run_dev_all.sh"), *args],
                          capture_output=True, text=True, timeout=60)


def test_run_all_script_refuses_an_output_dir_outside_the_project_area(tmp_path):
    """Regression: an empty shell variable turned the output path into /dev_v06 and the failure was not noticed."""
    (tmp_path / "manifest.json").write_text("[]")
    for bad in ["/dev_v06", "dev_v06", "/tmp/out"]:
        r = _run08(str(tmp_path), bad)
        assert r.returncode == 1 and "REFUSING" in r.stdout, (bad, r.stdout, r.stderr)


def test_run_all_script_refuses_a_missing_benchmark():
    r = _run08("/nonexistent/bench", "/srv/arbiter_root/arbiter/runs/x")
    assert r.returncode == 1 and "manifest.json" in r.stdout


def test_run_all_script_stops_when_a_system_fails():
    s = (Path(__file__).resolve().parent.parent / "scripts" / "08_run_dev_all.sh").read_text()
    assert "FAILED -- stopping" in s and "if ! " in s


def test_serve_scripts_pass_the_api_key_through_the_environment_not_the_command_line():
    """Regression: a key given as --api-key is visible to every user of the host through `ps`."""
    for name in ("06_serve_model.sh", "03_vllm_smoke.sh"):
        code = "\n".join(l for l in (Path(__file__).resolve().parent.parent / "scripts" / name).read_text().splitlines() if not l.lstrip().startswith("#"))
        assert "--api-key" not in code and "VLLM_API_KEY=" in code, name
