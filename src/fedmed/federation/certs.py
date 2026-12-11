"""Credentials for a Deployment: a certificate authority, the Server's TLS certificate and Hospital keys.

Demo credentials for one machine: the Server certificate is valid for `localhost` and
`127.0.0.1` only, and every file lives in one folder that git ignores.
"""

import datetime as dt
import ipaddress
import logging
from dataclasses import dataclass
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from fedmed.results import hospital_name

logger = logging.getLogger(__name__)

VALIDITY = dt.timedelta(days=30)
RENEW_WITHIN = dt.timedelta(days=1)
"""A Server certificate this close to expiry is replaced, so a run never starts with one about to lapse."""


@dataclass(frozen=True)
class Credentials:
    """Where the credentials of one Deployment are."""

    folder: Path

    @property
    def ca_cert(self) -> Path:
        return self.folder / "ca.crt"

    @property
    def server_cert(self) -> Path:
        return self.folder / "server.crt"

    @property
    def server_key(self) -> Path:
        return self.folder / "server.key"

    def hospital_key(self, hospital: int) -> Path:
        """The Hospital's private key, in OpenSSH format as Flower's SuperNode reads it."""
        return self.folder / hospital_name(hospital).lower().replace(" ", "-")

    def hospital_public_key(self, hospital: int) -> Path:
        """The public half, which the Server registers to let this Hospital in."""
        return self.hospital_key(hospital).with_suffix(".pub")

    def server_cert_is_current(self) -> bool:
        """Whether the CA and the Server certificate exist and the certificate is not about to expire."""
        if not all(f.exists() for f in (self.ca_cert, self.server_cert, self.server_key)):
            return False
        cert = x509.load_pem_x509_certificate(self.server_cert.read_bytes())
        return cert.not_valid_after_utc > dt.datetime.now(dt.UTC) + RENEW_WITHIN


def create(folder: Path, num_hospitals: int, force: bool = False) -> Credentials:
    """Create the CA, the Server certificate and one key pair per Hospital in `folder`.

    Files that exist are kept, so registered Hospital keys stay valid, unless `force`; a
    Server certificate close to expiry is replaced with a new CA, which leaves the Hospital
    keys valid because they are not signed by the CA. The CA's private key is not stored:
    it signs the Server certificate once, so nobody can issue another certificate the
    Hospitals would trust. Private keys are readable by their owner only.
    """
    credentials = Credentials(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if force or not credentials.server_cert_is_current():
        if credentials.server_cert.exists() and not force:
            logger.info("Server certificate missing parts or about to expire: issuing a new one")
        ca_key = ec.generate_private_key(ec.SECP384R1())
        ca_name = _name("fedmed certificate authority")
        ca = _certificate(ca_name, ca_name, ca_key.public_key(), ca_key, is_ca=True)
        server_key = ec.generate_private_key(ec.SECP384R1())
        server = _certificate(_name("localhost"), ca_name, server_key.public_key(), ca_key, is_ca=False)
        credentials.ca_cert.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
        credentials.server_cert.write_bytes(server.public_bytes(serialization.Encoding.PEM))
        _write_private(credentials.server_key, _pem(server_key))
    for hospital in range(num_hospitals):
        if credentials.hospital_key(hospital).exists() and not force:
            continue
        key = ec.generate_private_key(ec.SECP384R1())
        _write_private(
            credentials.hospital_key(hospital),
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.OpenSSH, serialization.NoEncryption()
            ),
        )
        credentials.hospital_public_key(hospital).write_bytes(
            key.public_key().public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
        )
    return credentials


def _write_private(path: Path, data: bytes) -> None:
    """Write a private key readable by its owner only (on POSIX; Windows ignores the mode)."""
    path.unlink(missing_ok=True)
    path.touch(mode=0o600)
    path.chmod(0o600)  # touch's mode is masked by the umask
    path.write_bytes(data)


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _certificate(
    subject: x509.Name,
    issuer: x509.Name,
    public_key: ec.EllipticCurvePublicKey,
    signing_key: ec.EllipticCurvePrivateKey,
    *,
    is_ca: bool,
) -> x509.Certificate:
    now = dt.datetime.now(dt.UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(public_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + VALIDITY)
        .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
    )
    if not is_ca:
        names = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
        builder = builder.add_extension(x509.SubjectAlternativeName(names), critical=False)
    return builder.sign(signing_key, hashes.SHA256())


def _pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
