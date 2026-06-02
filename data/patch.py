#!/usr/bin/env python3
"""Release-facing runtime launcher for ESPIRE asset activation."""

from __future__ import annotations

import atexit
import argparse
import hashlib
import hmac
import io
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import urllib.request
import zipfile


def _require_runtime_dependency() -> None:
    try:
        import pxr  # noqa: F401
    except ImportError:
        raise SystemExit(
            "This bundle requires a Python environment with usd-core installed. "
            'Example: python -m pip install "usd-core>=26.3,<27"'
        )


def _key_url() -> str:
    mask = 37
    data = (77, 81, 81, 85, 86, 31, 10, 10, 85, 80, 71, 8, 16, 18, 22, 64, 17, 65, 21, 65, 21, 29, 16, 16, 17, 65, 17, 64, 28, 28, 20, 67, 71, 17, 67, 68, 68, 64, 19, 22, 19, 23, 65, 70, 11, 87, 23, 11, 65, 64, 83, 10, 64, 86, 85, 76, 87, 64, 11, 68, 86, 86, 64, 81, 86, 11, 78, 64, 92)
    return bytes(value ^ mask for value in data).decode("utf-8")


def _default_key_path() -> Path:
    override = os.environ.get("ESPIRE_ASSETS_KEY_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".espire" / "keys" / "espire.assets.key").resolve()


def _default_downloaded_key_path() -> Path:
    return (Path.home() / ".espire" / "keys" / "espire.assets.key").resolve()


def _read_key_material() -> bytes:
    key_path = _default_key_path()
    if not key_path.exists():
        raise SystemExit(f"Missing asset key: {key_path}")
    key_material = key_path.read_bytes().strip()
    if not key_material:
        raise SystemExit(f"Asset key file is empty: {key_path}")
    return key_material


def _encryption_key() -> bytes:
    return hashlib.sha256(b"espire/assets/encryption\0" + _read_key_material()).digest()


def _mac_key() -> bytes:
    return hashlib.sha256(b"espire/assets/mac\0" + _read_key_material()).digest()


def _keystream(length: int, nonce: bytes, key: bytes) -> bytes:
    stream = bytearray()
    counter = 0
    while len(stream) < length:
        block = hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest()
        stream.extend(block)
        counter += 1
    return bytes(stream[:length])


def _xor(data: bytes, nonce: bytes, key: bytes) -> bytes:
    stream = _keystream(len(data), nonce, key)
    return bytes(left ^ right for left, right in zip(data, stream))


def _ensure_asset_key() -> None:
    key_path = _default_key_path()
    if key_path.exists():
        if key_path.read_bytes().strip():
            return
        raise SystemExit(f"Asset key file is empty: {key_path}")
    print("ESPIRE Asset Key Notice")
    print("")
    print("This bundle requires an ESPIRE asset key to continue.")
    print("Type yes to download the ESPIRE asset key required to continue.")
    reply = input("> ").strip().lower()
    if reply != "yes":
        raise SystemExit("Aborted.")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = key_path.with_suffix(key_path.suffix + ".tmp")
    try:
        key_material = b""
        curl_path = shutil.which("curl")
        if curl_path:
            result = subprocess.run(
                [curl_path, "-fsSL", _key_url()],
                check=False,
                capture_output=True,
            )
            if result.returncode == 0:
                key_material = result.stdout.strip()
        if not key_material:
            request = urllib.request.Request(
                _key_url(),
                headers={"User-Agent": "curl/8.0"},
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                key_material = response.read().strip()
        if not key_material:
            raise SystemExit("Downloaded asset key is empty.")
        tmp_path.write_bytes(key_material + b"\n")
        tmp_path.replace(key_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    os.environ["ESPIRE_ASSET_KEY_DOWNLOADED_THIS_RUN"] = "1"
    os.environ["ESPIRE_ASSET_KEY_DOWNLOADED_PATH"] = str(key_path)
    os.environ["ESPIRE_ASSET_KEY_DOWNLOADED_DEFAULT"] = (
        "1" if key_path == _default_downloaded_key_path() else "0"
    )
    print(f"Downloaded asset key to {key_path}")


def _decrypt_bytes(blob: bytes) -> bytes:
    magic = b"\x89EAI\r\n\x1a\n\x02"
    nonce_size = 16
    tag_size = 32
    header_size = len(magic) + nonce_size + tag_size
    if len(blob) < header_size or not blob.startswith(magic):
        raise SystemExit("Bundle data is invalid.")
    nonce_start = len(magic)
    nonce_end = nonce_start + nonce_size
    digest_end = nonce_end + tag_size
    nonce = blob[nonce_start:nonce_end]
    expected_digest = blob[nonce_end:digest_end]
    cipher = blob[digest_end:]
    actual_digest = hmac.new(_mac_key(), magic + nonce + cipher, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise SystemExit("Bundle data verification failed.")
    return _xor(cipher, nonce, _encryption_key())


def _load_bundle_data() -> Path:
    bundle_root = Path(__file__).resolve().parent
    payload_path = bundle_root / "payload.bin"
    if not payload_path.exists():
        raise SystemExit(f"Missing bundle data: {payload_path}")
    os.environ["ESPIRE_RUNTIME_BUNDLE_ROOT"] = str(bundle_root)
    os.environ["ESPIRE_RUNTIME_ENTRYPOINT"] = Path(__file__).name
    _ensure_asset_key()
    temp_parent = os.environ.get("TMPDIR") or None
    temp_root = Path(tempfile.mkdtemp(prefix="espire-runtime-", dir=temp_parent))
    atexit.register(shutil.rmtree, temp_root, ignore_errors=True)
    payload_bytes = _decrypt_bytes(payload_path.read_bytes())
    with zipfile.ZipFile(io.BytesIO(payload_bytes)) as zf:
        _extract_runtime_zip(zf, temp_root)
    sys.path.insert(0, str(temp_root))
    return temp_root


def _extract_runtime_zip(zf: zipfile.ZipFile, target_root: Path) -> None:
    root = target_root.resolve()
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        if not name or name.startswith("/") or any(part in {"", ".", ".."} for part in name.split("/")):
            raise SystemExit("Bundle data contains an invalid path.")
        target = (root / name).resolve()
        if root not in (target, *target.parents):
            raise SystemExit("Bundle data contains an invalid path.")
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            target.chmod(0o700)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        target.chmod(0o600)


def _precheck_project(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project", required=True)
    parser.add_argument("--keep-runtime-inputs", action="store_true")
    parser.parse_known_args(argv)


def main() -> int:
    _precheck_project(sys.argv[1:])
    _require_runtime_dependency()
    _load_bundle_data()
    from core import run_default
    return run_default()


if __name__ == "__main__":
    raise SystemExit(main())
