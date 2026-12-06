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
    fedmed_logger = logging.getLogger("fedmed")
    saved = fedmed_logger.handlers[:]
    fedmed_logger.handlers.clear()
    try:
        logs.configure(via_flower=True)
        assert fedmed_logger.handlers == logging.getLogger("flwr").handlers
    finally:
        fedmed_logger.handlers[:] = saved
