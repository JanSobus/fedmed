"""Credentials for a Deployment: a certificate authority, the Server's TLS certificate and Hospital keys.

Demo credentials for one machine: the Server certificate is valid for `localhost` and
`127.0.0.1` only, and every file lives in one folder that git ignores.
"""

import datetime as dt
import ipaddress
from dataclasses import dataclass
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

VALIDITY = dt.timedelta(days=30)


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
        return self.folder / f"hospital-{chr(ord('a') + hospital)}"

    def hospital_public_key(self, hospital: int) -> Path:
        """The public half, which the Server registers to let this Hospital in."""
        return self.hospital_key(hospital).with_suffix(".pub")


def create(folder: Path, num_hospitals: int, force: bool = False) -> Credentials:
    """Create the CA, the Server certificate and one key pair per Hospital in `folder`.

    Files that exist are kept, so registered Hospital keys stay valid, unless `force`. The
    CA's private key is not stored: it signs the Server certificate once, so nobody can
    issue another certificate the Hospitals would trust.
    """
    credentials = Credentials(folder)
    folder.mkdir(parents=True, exist_ok=True)
    server_files = (credentials.ca_cert, credentials.server_cert, credentials.server_key)
    if force or not all(f.exists() for f in server_files):
        ca_key = ec.generate_private_key(ec.SECP384R1())
        ca_name = _name("fedmed certificate authority")
        ca = _certificate(ca_name, ca_name, ca_key.public_key(), ca_key, is_ca=True)
        server_key = ec.generate_private_key(ec.SECP384R1())
        server = _certificate(_name("localhost"), ca_name, server_key.public_key(), ca_key, is_ca=False)
        credentials.ca_cert.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
        credentials.server_cert.write_bytes(server.public_bytes(serialization.Encoding.PEM))
        credentials.server_key.write_bytes(_pem(server_key))
    for hospital in range(num_hospitals):
        if credentials.hospital_key(hospital).exists() and not force:
            continue
        key = ec.generate_private_key(ec.SECP384R1())
        credentials.hospital_key(hospital).write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.OpenSSH, serialization.NoEncryption()
            )
        )
        credentials.hospital_public_key(hospital).write_bytes(
            key.public_key().public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
        )
    return credentials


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
