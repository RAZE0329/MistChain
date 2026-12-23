"""Keys, signatures, TLS certificates and the masks for secure aggregation.

Signatures: every device has its own Ed25519 key. The private key never leaves the device; the public
key goes to the server when the device registers. Each update is signed over (device, round, rows,
SHA-256 of the update). A fog node checks the signature when the update arrives, and the server checks
it again, so an update changed between the device and the server is caught and blamed on the node
that changed it, not on the device.

TLS: the federation runs its own certificate authority. Each computer has its own certificate from it,
and every client trusts only that authority, so traffic is encrypted, a stranger cannot pose as the
server or a fog node, and one computer's key cannot be used to pose as another computer.

Secure aggregation: in aggregate mode, fog nodes add pairwise masks to their combined updates, as in
Bonawitz et al. (2017). Each pair of nodes agrees a secret by X25519; one adds the mask made from it,
the other subtracts it, so the masks cancel in the sum. The server learns the sum of the nodes'
updates and nothing about any one node's. Values are fixed-point integers modulo 2^64, so the masks
cancel exactly.
"""
from __future__ import annotations

import datetime
import hashlib
import ipaddress
import json
from pathlib import Path

import numpy as np
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.x509.oid import NameOID

# Signatures --------------------------------------------------------------------------------------


def signed_message(device: int, round_no: int, n: int, update_hash: str) -> bytes:
    return json.dumps({"what": "bcfl-ids update", "device": device, "round": round_no, "n": n, "update_hash": update_hash}, sort_keys=True).encode()


class SigningKey:
    def __init__(self, key: Ed25519PrivateKey | None = None) -> None:
        self.key = key or Ed25519PrivateKey.generate()

    @classmethod
    def from_private_hex(cls, private_hex: str) -> "SigningKey":
        return cls(Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_hex)))

    def private_hex(self) -> str:
        return self.key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()).hex()

    def public_hex(self) -> str:
        return self.key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    def sign(self, device: int, round_no: int, n: int, update_hash: str) -> str:
        return self.key.sign(signed_message(device, round_no, n, update_hash)).hex()


def load_or_make_key(path: str | Path) -> SigningKey:
    """A key kept in a file, so a device or fog node that restarts is still itself. Made if missing."""
    path = Path(path)
    if path.exists():
        return SigningKey.from_private_hex(path.read_text().strip())
    key = SigningKey()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key.private_hex())
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return key


def verify(public_hex: str, signature_hex: str | None, device: int, round_no: int, n: int, update_hash: str) -> bool:
    return verify_raw(public_hex, signature_hex, signed_message(device, round_no, n, update_hash))


def verify_raw(public_hex: str, signature_hex: str | None, message: bytes) -> bool:
    if not signature_hex or not public_hex:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_hex)).verify(bytes.fromhex(signature_hex), message)
        return True
    except (InvalidSignature, ValueError):
        return False


def valid_public_key(public_hex) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_hex))
        return True
    except (ValueError, TypeError):
        return False


# TLS ---------------------------------------------------------------------------------------------


def _name(common: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "BCFL-IDS federation"), x509.NameAttribute(NameOID.COMMON_NAME, common)])


def _write_key(key, path: Path) -> None:
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    try:
        path.chmod(0o600)
    except OSError:  # some file systems do not support it
        pass


def _cert_name(host: str) -> str:
    return "".join(c if c.isalnum() or c in "-." else "_" for c in host)


def make_certificates(folder: str | Path, hosts: list[str], days: int = 30) -> dict:
    """A certificate authority, and a certificate of its own for each host name or address.

    Returns {"ca": path, "hosts": {host: {"cert": path, "key": path}}}. Every process gets ca.pem;
    each computer also gets its own <host>.pem and <host>.key, and no other computer's key. The
    authority's own key is not kept, so no one can issue more certificates for this federation later.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    start, end = now - datetime.timedelta(minutes=5), now + datetime.timedelta(days=days)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (x509.CertificateBuilder().subject_name(_name("BCFL-IDS federation CA")).issuer_name(_name("BCFL-IDS federation CA"))
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False, key_encipherment=False,
                                       data_encipherment=False, key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
          .sign(ca_key, hashes.SHA256()))
    (folder / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    out: dict = {"ca": str(folder / "ca.pem"), "hosts": {}}
    for host in hosts:
        names: list[x509.GeneralName] = []
        for h in [host] + (["localhost"] if host == "127.0.0.1" else []):
            try:
                names.append(x509.IPAddress(ipaddress.ip_address(h)))
            except ValueError:
                names.append(x509.DNSName(h))
        key = ec.generate_private_key(ec.SECP256R1())
        cert = (x509.CertificateBuilder().subject_name(_name(host)).issuer_name(ca.subject).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
                .add_extension(x509.SubjectAlternativeName(names), critical=False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
                .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(ca_key, hashes.SHA256()))
        base = folder / _cert_name(host)
        Path(f"{base}.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        _write_key(key, Path(f"{base}.key"))
        out["hosts"][host] = {"cert": f"{base}.pem", "key": f"{base}.key"}
    return out


def certificate_files(folder: str | Path, host: str | None) -> dict:
    """The files one process needs: the authority, and its own certificate if it serves (`host`)."""
    folder = Path(folder)
    files = {"ca": str(folder / "ca.pem")}
    if host:
        base = folder / _cert_name(host)
        files |= {"cert": f"{base}.pem", "key": f"{base}.key"}
    for path in files.values():
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} is missing: make it with `run certs --dir {folder} --hosts ...`")
    return files


# Secure aggregation ------------------------------------------------------------------------------

SCALE_BITS = 24  # fixed point: a value v travels as round(v * 2^24)
_LIMIT = 2.0 ** 62  # keeps the sum of many nodes' values clear of overflow


class MaskingKey:
    """A fog node's X25519 key for agreeing pairwise mask secrets with the other fog nodes."""

    def __init__(self) -> None:
        self.key = X25519PrivateKey.generate()

    def public_hex(self) -> str:
        return self.key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    def pair_secret(self, other_public_hex: str) -> bytes:
        return self.key.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(other_public_hex)))


def valid_mask_key(public_hex) -> bool:
    try:
        X25519PublicKey.from_public_bytes(bytes.fromhex(public_hex))
        return True
    except (ValueError, TypeError):
        return False


def mask_fingerprint(public_hex: str) -> str:
    """A short name for a masking key, so a share can say which key it was masked with."""
    return hashlib.sha256(public_hex.encode()).hexdigest()[:16]


def _stream(secret: bytes, round_no: int, length: int) -> np.ndarray:
    """`length` pseudo-random uint64 values from a pair's secret, different every round (ChaCha20)."""
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=f"bcfl-ids mask, round {round_no}".encode()).derive(secret)
    encryptor = Cipher(algorithms.ChaCha20(key, b"\0" * 16), mode=None).encryptor()
    return np.frombuffer(encryptor.update(b"\0" * (8 * length)), dtype=np.uint64)


def to_fixed(values: np.ndarray) -> np.ndarray:
    scaled = np.round(np.asarray(values, dtype=np.float64) * 2.0 ** SCALE_BITS)
    if not np.all(np.isfinite(scaled)) or np.abs(scaled).max(initial=0.0) >= _LIMIT / 1024:
        raise ValueError("value too large for secure aggregation")
    return scaled.astype(np.int64).view(np.uint64)


def from_fixed(total: np.ndarray) -> np.ndarray:
    return total.view(np.int64).astype(np.float64) / 2.0 ** SCALE_BITS


def mask(values: np.ndarray, me: str, key: MaskingKey, peers: dict[str, str], round_no: int) -> np.ndarray:
    """This node's values in fixed point, plus its masks with every other node in `peers` (name -> public key)."""
    out = to_fixed(values)
    for other in sorted(peers):
        if other == me:
            continue
        stream = _stream(key.pair_secret(peers[other]), round_no, len(out))
        out = out + stream if me < other else out - stream  # uint64 arithmetic wraps, as modular arithmetic should
    return out


def unmask_sum(masked: list[np.ndarray]) -> np.ndarray:
    """The sum of every node's values. Correct only if every node in the pairing sent its share."""
    total = np.zeros_like(masked[0])
    for m in masked:
        total = total + m
    return from_fixed(total)
