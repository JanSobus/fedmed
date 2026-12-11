import socket
from pathlib import Path

import pytest

from fedmed import results
from fedmed.federation import certs, deploy

TINY_RUN: dict[str, str | float] = {
    "dataset": "synthetic",
    "num-hospitals": 2,
    "num-rounds": 1,
    "epsilon": 4.0,
}


def nothing_listens_on(port: int) -> bool:
    """No process accepts connections on `port`. (Binding it is no test: on Linux a port that
    just carried connections stays unbindable for a while after every process has exited.)"""
    with socket.socket() as s:
        return s.connect_ex((deploy.HOST, port)) != 0


def flags(command: list[str]) -> dict[str, str | None]:
    """`--flag value` and bare `--flag` arguments of a command line, by flag."""
    parsed: dict[str, str | None] = {}
    for i, arg in enumerate(command):
        if arg.startswith("--"):
            value = command[i + 1] if i + 1 < len(command) else None
            parsed[arg] = None if value is None or value.startswith("--") else value
    return parsed


def test_the_superlink_serves_tls_and_admits_only_registered_hospitals(tmp_path: Path) -> None:
    credentials = certs.Credentials(tmp_path)
    superlink = flags(deploy.superlink_command(credentials, deploy.Ports()))

    assert superlink["--ssl-ca-certfile"] == str(credentials.ca_cert)
    assert superlink["--ssl-certfile"] == str(credentials.server_cert)
    assert superlink["--ssl-keyfile"] == str(credentials.server_key)
    assert "--enable-supernode-auth" in superlink
    assert "--insecure" not in superlink
    assert superlink["--port"] == str(deploy.Ports().server)


def test_each_hospital_verifies_the_server_and_signs_in_with_its_own_key(tmp_path: Path) -> None:
    credentials = certs.Credentials(tmp_path)
    ports = deploy.Ports()
    supernodes = [flags(deploy.supernode_command(credentials, h, 3, ports)) for h in range(3)]

    for hospital, supernode in enumerate(supernodes):
        assert supernode["--superlink"] == f"127.0.0.1:{ports.server}"
        assert supernode["--root-certificates"] == str(credentials.ca_cert)
        assert supernode["--auth-supernode-private-key"] == str(credentials.hospital_key(hospital))
        assert supernode["--node-config"] == f"partition-id={hospital} num-partitions=3"
        assert "--insecure" not in supernode
    runtime_ports = {s["--port"] for s in supernodes}
    assert len(runtime_ports) == 3
    assert str(ports.server) not in runtime_ports


@pytest.mark.slow
@pytest.mark.deployment
def test_a_deployment_over_tls_writes_a_results_file_and_stops_every_process(
    tmp_path: Path, project_root: Path
) -> None:
    credentials = certs.create(tmp_path / "certs", num_hospitals=2)
    ports = deploy.Ports()
    overrides = TINY_RUN | {"runs-dir": (tmp_path / "runs").as_posix()}

    path = deploy.run(project_root, credentials, overrides, tmp_path / "work", ports=ports, timeout=600)

    run = results.read(path)
    assert run.config["engine"] == "deployment"
    assert [r.round for r in run.rounds] == [0, 1]
    assert set(run.rounds[1].budget_spent) == {"0", "1"}  # both Hospitals trained with DP
    assert all(nothing_listens_on(p) for p in (ports.server, ports.hospital(0), ports.hospital(1)))


@pytest.mark.slow
@pytest.mark.deployment
def test_a_hospital_whose_key_is_not_registered_is_refused(tmp_path: Path, project_root: Path) -> None:
    credentials = certs.create(tmp_path / "certs", num_hospitals=3)
    overrides = TINY_RUN | {"runs-dir": (tmp_path / "runs").as_posix()}

    with deploy.Deployment(credentials, tmp_path / "work") as deployment:
        for hospital in (0, 1):
            deployment.register(hospital)
            deployment.start_hospital(hospital, num_hospitals=2)
        intruder = deployment.start_hospital(2, num_hospitals=3)  # holds a key, never registered

        # The Server refuses it at sign-in, and it gives up.
        assert intruder.wait(timeout=120) != 0, deployment.log_tail("hospital-c")
        assert "Failed to activate SuperNode" in deployment.log_tail("hospital-c")
        deployment.run(project_root, overrides, timeout=600)  # the registered Hospitals still train

    assert len(list((tmp_path / "runs").glob("*.json"))) == 1
