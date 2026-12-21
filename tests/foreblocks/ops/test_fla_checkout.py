from foreblocks.integrations.fla import backend


def test_checkout_discovery_skips_empty_submodule(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "_repo_root", lambda: tmp_path)
    submodule = tmp_path / "third_party" / "flash-linear-attention"
    standalone = tmp_path / "flash-linear-attention"
    submodule.mkdir(parents=True)
    assert not backend.has_fla_checkout()

    (standalone / "fla").mkdir(parents=True)
    assert backend.has_fla_checkout()
    assert backend.fla_path() == standalone

    (submodule / "fla").mkdir()
    assert backend.fla_path() == submodule
