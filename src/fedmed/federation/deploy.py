"""A Deployment: the same Flower app with the Server and each Hospital in its own process.

Flower's deployment engine runs the Server as a SuperLink and each Hospital as a
SuperNode. Here they all run on one machine, but talk as they would across a network:
over TLS against the project's certificate authority, and each Hospital signs in with
its own Hospital key, which the SuperLink accepts only once it has been registered.
"""

import contextlib
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import IO, Self

from fedmed.federation.certs import Credentials
from fedmed.federation.launch import FLWR_ENV, Overrides, run_config
from fedmed.federation.settings import RunSettings

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
CONNECTION = "fedmed"
"""The name of the SuperLink connection in the Deployment's own Flower settings."""


@dataclass(frozen=True)
class Ports:
    """The SuperLink's port and the first of the SuperNodes' local runtime ports."""

    superlink: int = 9443
    first_supernode: int = 9500

    def supernode(self, hospital: int) -> int:
        return self.first_supernode + hospital


def superlink_command(credentials: Credentials, ports: Ports) -> list[str]:
    """The Server: TLS on, and only registered Hospital keys admitted."""
    return [
        "flower-superlink",
        "--ssl-ca-certfile",
        str(credentials.ca_cert),
        "--ssl-certfile",
        str(credentials.server_cert),
        "--ssl-keyfile",
        str(credentials.server_key),
        "--enable-supernode-auth",
        "--disable-runtime-dependency-installation",
        "--port",
        str(ports.superlink),
    ]


def supernode_command(credentials: Credentials, hospital: int, num_hospitals: int, ports: Ports) -> list[str]:
    """One Hospital: verifies the Server against the CA and signs in with its Hospital key."""
    return [
        "flower-supernode",
        "--superlink",
        f"{HOST}:{ports.superlink}",
        "--root-certificates",
        str(credentials.ca_cert),
        "--auth-supernode-private-key",
        str(credentials.hospital_key(hospital)),
        "--node-config",
        f"partition-id={hospital} num-partitions={num_hospitals}",
        "--port",
        str(ports.supernode(hospital)),
    ]


class DeploymentError(RuntimeError):
    """A Flower process failed; the message names it and quotes the end of its log."""


@dataclass
class Deployment:
    """A running SuperLink and the SuperNodes started on it; every process stops on exit.

    Flower's CLI settings (the `fedmed` SuperLink connection and its CA) live in
    `work/flwr-home`, so the user's own `~/.flwr` is never read or changed. Each
    process logs to `work/logs/`.
    """

    credentials: Credentials
    work: Path
    ports: Ports = field(default_factory=Ports)
    _processes: dict[str, subprocess.Popen[bytes]] = field(
        default_factory=dict[str, "subprocess.Popen[bytes]"]
    )
    _logs: list[IO[bytes]] = field(default_factory=list[IO[bytes]])

    @property
    def env(self) -> dict[str, str]:
        return os.environ | FLWR_ENV | {"FLWR_HOME": str(self.work / "flwr-home")}

    def __enter__(self) -> Self:
        (self.work / "logs").mkdir(parents=True, exist_ok=True)
        (self.work / "flwr-home").mkdir(parents=True, exist_ok=True)
        connection = [
            "[superlink]",
            f'default = "{CONNECTION}"',
            "",
            f"[superlink.{CONNECTION}]",
            f'address = "{HOST}:{self.ports.superlink}"',
            f'root-certificates = "{self.credentials.ca_cert.resolve().as_posix()}"',
        ]
        (self.work / "flwr-home" / "config.toml").write_text("\n".join(connection) + "\n", encoding="utf-8")
        try:
            self._start("superlink", superlink_command(self.credentials, self.ports))
            self._wait_until_listening("superlink", self.ports.superlink)
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.stop()

    def register(self, hospital: int) -> None:
        """Let a Hospital in: register its public key with the SuperLink."""
        public_key = str(self.credentials.hospital_public_key(hospital))
        completed = subprocess.run(
            [_executable("flwr"), "supernode", "register", public_key, CONNECTION],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise DeploymentError(
                f"registering Hospital {hospital} failed:\n{completed.stdout}{completed.stderr}"
            )

    def start_hospital(self, hospital: int, num_hospitals: int) -> subprocess.Popen[bytes]:
        """Start a Hospital's SuperNode, registered or not."""
        return self._start(
            f"supernode-{hospital}", supernode_command(self.credentials, hospital, num_hospitals, self.ports)
        )

    def run(self, project: Path, overrides: Overrides, timeout: float) -> None:
        """Run the Flower app in `project` once on this Deployment, until it finishes.

        Fails fast if the SuperLink or a SuperNode that was up when the run started stops:
        the Server would otherwise wait for that Hospital forever.
        """
        watched = {name: p for name, p in self._processes.items() if p.poll() is None}
        command = [
            _executable("flwr"), "run", str(project), CONNECTION, "--stream",
            "--run-config", run_config(overrides),
        ]  # fmt: skip
        flwr_run = self._start("flwr-run", command)
        deadline = time.monotonic() + timeout
        while (code := flwr_run.poll()) is None:
            for name, process in watched.items():
                if process.poll() is not None:
                    raise DeploymentError(f"{name} stopped during the run:\n{self.log_tail(name)}")
            if time.monotonic() > deadline:
                raise DeploymentError(
                    f"the run took longer than {timeout:.0f} s:\n{self.log_tail('flwr-run')}"
                )
            time.sleep(1)
        if code != 0:
            raise DeploymentError(f"flwr run failed (exit code {code}):\n{self.log_tail('flwr-run')}")

    def log_tail(self, name: str, chars: int = 3000) -> str:
        for log in self._logs:
            log.flush()
        return (self.work / "logs" / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-chars:]

    def stop(self) -> None:
        """Stop every process this Deployment started, with its children."""
        for process in reversed(self._processes.values()):
            _stop_tree(process)
        self._processes.clear()
        for log in self._logs:
            log.close()
        self._logs.clear()

    def _start(self, name: str, command: list[str]) -> subprocess.Popen[bytes]:
        log = (self.work / "logs" / f"{name}.log").open("wb")
        self._logs.append(log)
        command = [_executable(command[0]), *command[1:]]
        process = subprocess.Popen(
            command,
            env=self.env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=sys.platform != "win32",  # its own process group, stopped as one
        )
        self._processes[name] = process
        return process

    def _wait_until_listening(self, name: str, port: int, timeout: float = 60) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._processes[name].poll() is not None:
                raise DeploymentError(f"{name} exited on start:\n{self.log_tail(name)}")
            with socket.socket() as s:
                if s.connect_ex((HOST, port)) == 0:
                    return
            time.sleep(0.5)
        raise DeploymentError(f"{name} did not listen on port {port} within {timeout:.0f} s")


def run(
    project: Path,
    credentials: Credentials,
    overrides: Overrides,
    work: Path,
    *,
    ports: Ports | None = None,
    timeout: float = 3600,
) -> Path:
    """Run one Federation as a Deployment and return its results file.

    Registers every Hospital's key, starts one SuperNode per Hospital, runs the app with
    `engine="deployment"` recorded, and stops every process again.
    """
    settings = RunSettings.from_pyproject(project / "pyproject.toml", **overrides)
    # The ServerApp runs in a process of Flower's choosing: give it an absolute results folder.
    overrides = overrides | {"engine": "deployment", "runs-dir": Path(settings.runs_dir).resolve().as_posix()}
    path = RunSettings.from_pyproject(project / "pyproject.toml", **overrides).results_path("federation")
    with Deployment(credentials, work, ports or Ports()) as deployment:
        for hospital in range(settings.num_hospitals):
            deployment.register(hospital)
        for hospital in range(settings.num_hospitals):
            deployment.start_hospital(hospital, settings.num_hospitals)
        logger.info("SuperLink and %d SuperNodes up over TLS; running", settings.num_hospitals)
        deployment.run(project, overrides, timeout)
    if not path.exists():
        raise DeploymentError(f"the run finished but wrote no results file at {path}")
    return path


def _executable(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise RuntimeError(f"{name} not found; run inside the project environment (`uv run ...`)")
    return found


def _stop_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop a process and every process it started (the SuperLink starts SuperExec children)."""
    if sys.platform == "win32":
        # Children outlive their parent on Windows; taskkill /T walks the tree from it.
        kill = ["taskkill", "/F", "/T", "/PID", str(process.pid)]
        subprocess.run(kill, capture_output=True, check=False)
        process.wait(timeout=10)
        return
    with contextlib.suppress(ProcessLookupError):  # the whole group, even if the leader has exited
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
