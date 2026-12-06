import logging

import pytest

from fedmed import logs


def test_info_records_reach_stderr_once(capsys: pytest.CaptureFixture[str]) -> None:
    root_handler = logging.StreamHandler()  # some imported library puts one on the root
    logging.getLogger().addHandler(root_handler)
    try:
        logs.configure()
        logs.configure()  # idempotent: no second handler
        logging.getLogger("fedmed.example").info("hello")
        assert capsys.readouterr().err.count("hello") == 1
    finally:
        logging.getLogger().removeHandler(root_handler)


def test_via_flower_uses_flowers_handlers() -> None:
    logs.configure(via_flower=True)
    assert logging.getLogger("fedmed").handlers == logging.getLogger("flwr").handlers
