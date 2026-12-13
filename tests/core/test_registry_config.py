import pytest
from pydantic import ValidationError

from tricky_doors.core.config import AppConfig, load_config
from tricky_doors.core.registry import Registry


def test_registry_register_create_and_duplicates():
    r = Registry("thing")

    @r.register("a")
    def make_a(x=1):
        return ("a", x)

    assert r.create("a", x=2) == ("a", 2)
    assert "a" in r and r.names() == ["a"]
    with pytest.raises(ValueError):
        r.register("a")(make_a)
    with pytest.raises(KeyError, match="Available"):
        r.create("missing")


def test_all_shipped_configs_validate(cfg_path):
    for name in ["default", "eval_b0", "eval_b1", "eval_b2", "chain", "android"]:
        cfg = load_config(cfg_path(name))
        assert isinstance(cfg, AppConfig)


def test_model_perception_identity_options(cfg_path):
    cfg = load_config(cfg_path("model_perception"))
    identity_options = {
        "identity_mode": None,
        "identity_session_path": None,
        "resume_identity_session": False,
    }

    assert {name: cfg.perception.options[name] for name in identity_options} == identity_options
    assert identity_options.keys().isdisjoint(cfg.device.options)


def test_extends_and_overrides(cfg_path):
    cfg = load_config(cfg_path("eval_b0"), {"run": {"max_steps": 7}})
    assert cfg.router.kind == "fixed"
    assert cfg.skills == {"llm_direct": {}}
    assert cfg.run.max_steps == 7 and cfg.device.kind == "sim"     # inherited


def test_unknown_key_is_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("devize: {kind: sim}\n")
    with pytest.raises(ValidationError):
        load_config(p)
