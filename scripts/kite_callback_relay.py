"""Forward Zerodha OAuth callbacks to the OptionTrading.AmoSave GUI."""

from __future__ import annotations

import ipaddress
import os
import ssl
import subprocess
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse


def _build_ssl_context() -> ssl.SSLContext:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    cert_dir = Path(__file__).resolve().parents[1] / "data" / "certs"
    cert_path = cert_dir / "kite_callback.crt.pem"
    key_path = cert_dir / "kite_callback.key.pem"

    if not cert_path.exists() or not key_path.exists():
        cert_dir.mkdir(parents=True, exist_ok=True)
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name(
            [x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]
        )
        certificate = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.now(timezone.utc) - timedelta(days=1))
            .not_valid_after(datetime.now(timezone.utc) + timedelta(days=3650))
            .add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.DNSName("localhost"),
                        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    ]
                ),
                critical=False,
            )
            .add_extension(
                x509.BasicConstraints(ca=True, path_length=None),
                critical=True,
            )
            .add_extension(
                x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
                critical=False,
            )
            .sign(key, hashes.SHA256())
        )
        cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )

    if os.name == "nt":
        subprocess.run(
            ["certutil.exe", "-user", "-addstore", "Root", str(cert_path)],
            capture_output=True,
            text=True,
            check=False,
        )

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    return context


def main() -> None:
    frontend_base = os.environ.get(
        "UI_BASE_URL",
        "http://127.0.0.1:5173",
    ).rstrip("/")

    class CallbackRelayHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            token = params.get("request_token", [""])[0].strip()
            status = params.get("status", [""])[0].strip().lower()

            if token and (not status or status == "success"):
                query = urlencode({"status": "success", "request_token": token})
            else:
                query = urlencode({"status": "failed"})

            target = f"{frontend_base}/?{query}"
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 7049), CallbackRelayHandler)
    server.socket = _build_ssl_context().wrap_socket(server.socket, server_side=True)
    print("Kite callback relay running at https://127.0.0.1:7049")
    print(f"Forwarding successful callbacks to {frontend_base}/")

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
