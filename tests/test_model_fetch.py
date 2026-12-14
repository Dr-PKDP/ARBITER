from arbiter import model_fetch as M


def sibs():
    return [{"name": "config.json", "size": 10, "sha256": None},
            {"name": "model-00001.safetensors", "size": 100, "sha256": "aa"},
            {"name": "original/model-00001.safetensors", "size": 100, "sha256": "aa"},
            {"name": "metal/model.bin", "size": 50, "sha256": "bb"},
            {"name": "x.gguf", "size": 5, "sha256": "cc"}]


def test_duplicate_formats_are_excluded_from_the_plan():
    p = M.plan_files(sibs())
    assert set(p) == {"config.json", "model-00001.safetensors"}
    assert M.total_gb(p) == 110 / 1e9


def test_commit_prefix_check():
    assert M.check_prefix("1d4bf0f2ffabc", "1d4bf0f2ff")
    assert not M.check_prefix("deadbeef00", "1d4bf0f2ff")
    assert not M.check_prefix("", "1d4bf0f2ff")


def test_verify_download_detects_missing_and_truncated(tmp_path):
    p = M.plan_files(sibs())
    (tmp_path / "config.json").write_bytes(b"x" * 10)
    probs = M.verify_download(tmp_path, p)
    assert probs == ["missing model-00001.safetensors"]
    (tmp_path / "model-00001.safetensors").write_bytes(b"x" * 99)
    assert "size mismatch" in M.verify_download(tmp_path, p)[0]
    (tmp_path / "model-00001.safetensors").write_bytes(b"x" * 100)
    assert M.verify_download(tmp_path, p) == []


def test_lock_file_accumulates_models(tmp_path):
    lp = tmp_path / "models.lock.json"
    M.update_lock(lp, "a", {"commit": "1"}); M.update_lock(lp, "b", {"commit": "2"})
    import json
    assert set(json.loads(lp.read_text())) == {"a", "b"}
