from tricky_doors.app.main import main


def test_check_all_offline_configs(cfg_path, capsys):
    for name in ["default", "eval_b0", "eval_b1", "eval_b2", "chain"]:
        assert main(["--config", cfg_path(name), "--check"]) == 0
    assert "OK" in capsys.readouterr().out
