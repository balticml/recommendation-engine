from dataclasses import dataclass
from pathlib import Path

import pytest

from recommend.config import load_config


@dataclass
class Config:
    name: str = "x"
    epochs: int = 1
    rate: float = 1e-3


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text("name: demo\nepochs: 3\n", encoding="utf-8")
    return path


def test_file_values_replace_the_defaults(config_file: Path) -> None:
    assert load_config(Config, config_file) == Config(name="demo", epochs=3)


def test_overrides_win_and_are_parsed_as_yaml(config_file: Path) -> None:
    cfg = load_config(Config, config_file, ["epochs=5", "rate=0.5"])
    assert cfg == Config(name="demo", epochs=5, rate=0.5)
    assert isinstance(cfg.epochs, int)


def test_an_empty_file_gives_the_defaults(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_config(Config, empty) == Config()


def test_an_unknown_key_is_an_error_not_a_silent_default(config_file: Path) -> None:
    with pytest.raises(ValueError, match=r"unknown config key\(s\): \['epoch'\]"):
        load_config(Config, config_file, ["epoch=1"])


def test_an_override_without_equals_sign_is_an_error(config_file: Path) -> None:
    with pytest.raises(ValueError, match="key=value"):
        load_config(Config, config_file, ["epochs"])
