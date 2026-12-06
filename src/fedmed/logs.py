"""Logging setup shared by the CLI and the Server, which runs in Flower's own process."""

import logging

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure(level: int = logging.INFO, *, via_flower: bool = False) -> None:
    """Send the `fedmed` loggers' records to stderr, or through Flower's own handlers.

    Configures the package logger rather than the root logger: an imported library
    already puts a WARNING-level handler on the root, so `basicConfig` would be a no-op.
    `via_flower` is for code running inside a Flower app: Flower forwards what its
    `flwr` logger handles to `flwr run --stream`, and nothing written to stderr.
    Calling it again changes only the level.
    """
    logger = logging.getLogger("fedmed")
    logger.setLevel(level)
    if logger.handlers:
        return
    if via_flower:
        for handler in logging.getLogger("flwr").handlers:
            logger.addHandler(handler)
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
    logger.propagate = False  # the root's handler would print every record a second time
