import ipaddress
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from fedmed.federation import certs


def test_the_server_certificate_is_signed_by_the_ca_for_localhost(tmp_path: Path) -> None:
    created = certs.create(tmp_path, num_hospitals=2)

    ca = x509.load_pem_x509_certificate(created.ca_cert.read_bytes())
    server = x509.load_pem_x509_certificate(created.server_cert.read_bytes())
    server.verify_directly_issued_by(ca)  # raises if the CA did not sign it
    names = server.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert names.get_values_for_type(x509.DNSName) == ["localhost"]
    assert names.get_values_for_type(x509.IPAddress) == [ipaddress.ip_address("127.0.0.1")]


def test_each_hospital_gets_its_own_p384_key_pair_in_openssh_format(tmp_path: Path) -> None:
    created = certs.create(tmp_path, num_hospitals=2)

    for hospital in range(2):
        private = serialization.load_ssh_private_key(created.hospital_key(hospital).read_bytes(), None)
        public = serialization.load_ssh_public_key(created.hospital_public_key(hospital).read_bytes())
        assert isinstance(private, ec.EllipticCurvePrivateKey)
        assert isinstance(public, ec.EllipticCurvePublicKey)
        assert isinstance(private.curve, ec.SECP384R1)
        assert private.public_key() == public
    assert created.hospital_public_key(0).read_bytes() != created.hospital_public_key(1).read_bytes()


def test_existing_credentials_are_kept_unless_forced(tmp_path: Path) -> None:
    created = certs.create(tmp_path, num_hospitals=2)
    files = [created.ca_cert, created.server_cert, created.server_key, created.hospital_key(0)]
    before = [f.read_bytes() for f in files]

    certs.create(tmp_path, num_hospitals=3)
    assert [f.read_bytes() for f in files] == before
    assert created.hospital_key(2).exists()  # a Hospital added later gets its key

    certs.create(tmp_path, num_hospitals=3, force=True)
    assert all(f.read_bytes() != b for f, b in zip(files, before, strict=True))
