"""The caller's files, when EMS does not mount them: an sshfs mount of the caller's endpoint.

A request may carry an `EMS-Files` header naming an SFTP endpoint of its caller's, which speaks
SFTP straight on the connection, with no SSH: `address=host:port; secret=…` for a plain endpoint,
which sends a challenge EMS answers with the secret, or `address=host:port; tls=…; client=…` for
TLS, the endpoint's certificate (pinned) and the certificate and key EMS presents, PEM in base64.
Every path in that request is the caller's: EMS has no files of its own. It mounts the
endpoint read-write with sshfs, once for its files and once for the live streams read from it
(`Mounts`), each over up to `CONNECTIONS` connections, and the op runs on local paths for the request's, which `input`,
`output` and `output_dir` give it:

- An input (`file.path`) is read through the mount where it lies, so a tool seeks and reads only
  what it needs while it runs, and the page cache keeps what was read for the next op until the
  file's size or mtime changes.
- An output (`output.path`, `output.dir`) gets a place in the request's scratch, and what the op
  wrote is copied into the mount before the result goes out. A copy through sshfs has its bytes at
  the caller once it returns.
- A live stream the caller grants a watch (_4.24_) is read as it comes (`open_live`), for as long as
  the watch runs, the mount made again whenever it has gone; one it grants a page (_4.25_) or a
  transcode (_4.26_) to write is written as the bytes come (`open_written`).

Without a mount — no /dev/fuse or sshfs here, an endpoint that cannot be reached, a mount that
fails during the request — the request is refused as `files_unavailable`, which the caller tries
again later. The caller grants a request exactly its own paths for as long as it runs, so nothing
is listed and nothing else is asked for. sshfs makes each connection with files_connect.py.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import os
import posixpath
import shutil
import signal
import sys
import tempfile
import time
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .admission import current_op
from .errors import EmsError, FILES_UNAVAILABLE, NOT_FOUND, PATH_NOT_GRANTED, invalid

HEADER = "ems-files"
# sshfs runs it in place of ssh for every connection; it reads the endpoint from sshfs's environment.
CONNECT = f"{sys.executable} {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'files_connect.py')}"
# sshfs gives each open file one of a mount's connections, so one large read does not hold up the
# requests behind it, and a caller can serve the connections on several CPUs.
CONNECTIONS = 4


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    # Plain: the secret the challenge is answered with.
    secret: str = ""
    # TLS: the endpoint's certificate, and this side's certificate and key, all PEM.
    tls: str = ""
    client: str = ""

    @property
    def name(self) -> str:
        return f"{self.host}:{self.port}"


def parse_header(value: str) -> Endpoint:
    """`EMS-Files`'s value as an endpoint; an invalid request when anything is missing."""
    fields: dict[str, str] = {}
    for part in value.split(";"):
        key, sep, item = part.strip().partition("=")
        if sep:
            fields[key.strip()] = item.strip()
    address = fields.get("address", "")
    host, sep, port = address.rpartition(":")
    if not (sep and host and port.isdigit() and (fields.get("secret") or (fields.get("tls") and fields.get("client")))):
        raise invalid(f"{HEADER}: needs address=host:port, and secret, or tls and client")
    if fields.get("secret"):
        return Endpoint(host.strip("[]"), int(port), secret=fields["secret"])
    try:
        tls, client = (base64.b64decode(fields[name], validate=True).decode() for name in ("tls", "client"))
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise invalid(f"{HEADER}: tls and client are PEM in base64") from exc
    return Endpoint(host.strip("[]"), int(port), tls=tls, client=client)


def request_paths(body: Any) -> tuple[list[str], list[str], list[str]]:
    """Every path in a request body, at any depth: inputs (`file.path`, `mask.path`, `source.path`), outputs
    (`output.path`) and output directories (`output.dir`)."""
    inputs: list[str] = []
    outputs: list[str] = []
    dirs: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
            return
        if not isinstance(value, dict):
            return
        for key, child in value.items():
            if isinstance(child, dict):
                if key in ("file", "mask", "source") and isinstance(child.get("path"), str):
                    inputs.append(child["path"])
                if key == "output" and isinstance(child.get("path"), str):
                    outputs.append(child["path"])
                if key == "output" and isinstance(child.get("dir"), str):
                    dirs.append(child["dir"])
            walk(child)

    walk(body)
    return inputs, outputs, dirs


def _log(message: str) -> None:
    """One line on the service's log, for the request the running task serves."""
    print(f"ems: {current_op.get() or 'request'}: {message}", file=sys.stderr, flush=True)


def _caller_path(path: str) -> str:
    if not path.startswith("/"):
        raise EmsError(PATH_NOT_GRANTED, f"{path}: not an absolute path")
    return posixpath.normpath(path)


async def _unmount(point: str) -> None:
    """Take a mount off `point`, one whose sshfs died too, which stays in the table until then."""
    unmount = await asyncio.create_subprocess_exec("fusermount3", "-uz", point, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await unmount.wait()


class Mounts:
    """sshfs mounts of callers' endpoints, made on first use: one per endpoint for its files, and
    one for the live streams read from it (`live`), which holds no attributes.

    A mount whose sshfs has exited, its connection gone, is made again; one of an older endpoint
    at the same address (the caller restarted, with new keys) is let go.
    """

    def __init__(self, root: str | None = None):
        # Not under the scratch, which is swept: a sweep must never walk into a mount.
        self.root = root or os.path.join(tempfile.gettempdir(), "ems-mounts")
        self.possible = os.path.exists("/dev/fuse") and shutil.which("sshfs") is not None
        # By endpoint, and whether it is the one for live streams.
        self._held: dict[tuple[Endpoint, bool], tuple[str, asyncio.subprocess.Process]] = {}
        self._locks: dict[tuple[Endpoint, bool], asyncio.Lock] = {}

    def start(self) -> None:
        if self.possible:
            os.makedirs(self.root, exist_ok=True)

    async def mount(self, endpoint: Endpoint, live: bool = False) -> str:
        """Where `endpoint`'s `/` is mounted, for its files or for the `live` streams read from it;
        `files_unavailable` when it cannot be."""
        key = (endpoint, live)
        if not self.possible:
            raise EmsError(FILES_UNAVAILABLE, f"{endpoint.name}: this host cannot mount (no /dev/fuse or sshfs)")
        held = self._held.get(key)
        if held is not None and held[1].returncode is None:
            return held[0]
        async with self._locks.setdefault(key, asyncio.Lock()):
            held = self._held.get(key)
            if held is not None and held[1].returncode is None:
                return held[0]
            if held is not None:
                await self._let_go(key)
            for other in [each for each in self._held if each[0].name == endpoint.name and each[0] != endpoint]:
                await self._let_go(other)
            point = os.path.join(self.root, hashlib.sha256(repr(key).encode()).hexdigest()[:16])
            await _unmount(point)
            os.makedirs(point, exist_ok=True)
            env = {**os.environ, "EMS_FILES_ADDRESS": f"{endpoint.host}:{endpoint.port}"}
            if endpoint.tls:
                # sshfs connects as files need it, so the credentials stay while the mount does.
                ca, cert = point + ".ca.pem", point + ".cert.pem"
                for path, text, mode in ((ca, endpoint.tls, 0o644), (cert, endpoint.client, 0o600)):
                    with suppress(FileNotFoundError):
                        os.remove(path)
                    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "w") as f:
                        f.write(text)
                env.update(EMS_FILES_CA=ca, EMS_FILES_CERT=cert)
            else:
                env["EMS_FILES_SECRET"] = endpoint.secret
            process = await asyncio.create_subprocess_exec(
                "sshfs", f"{endpoint.host}:/", point, "-f",
                # A name is looked up at every open, and its attributes with it, so a file that changed is
                # never read from the page cache (auto_cache keeps it while size and mtime stay the
                # same). sshfs reads 64 KiB at a time with max_read raised, 32 KiB without. An open
                # file's attributes hold for a second: with none held the kernel asks for them at every
                # read, and the answer for a file the caller has on a distant disk waits behind the bytes
                # on their way from it. The mount for live streams holds none: a read answered with less
                # than it asked for makes the kernel take that place for the file's end for as long as it
                # holds the attributes, and the stream would end there.
                "-o", f"ssh_command={CONNECT},max_conns={CONNECTIONS},max_read=262144,rw,cache=no,auto_cache,attr_timeout={0 if live else 1},entry_timeout=0,negative_timeout=0",
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                start_new_session=True, env=env,
            )
            # A look at a mount waits on the caller's answer, so it is made off the event loop.
            deadline = time.monotonic() + 20
            while not await asyncio.to_thread(os.path.ismount, point):
                if process.returncode is not None or time.monotonic() > deadline:
                    if process.returncode is None:
                        process.kill()
                    error = (await process.stderr.read()).decode(errors="replace").strip()
                    await process.wait()
                    await _unmount(point)
                    raise EmsError(FILES_UNAVAILABLE, f"{endpoint.name}: sshfs: {error or 'no mount'}")
                await asyncio.sleep(0.05)
            self._held[key] = (point, process)
            _log(f"mounted {endpoint.name}{' for live streams' if live else ''}")
            return point

    async def drop(self, endpoint: Endpoint, live: bool = False) -> None:
        """Let go of a mount that failed a request; the next one mounts again."""
        key = (endpoint, live)
        async with self._locks.setdefault(key, asyncio.Lock()):
            if key in self._held:
                await self._let_go(key)

    async def _let_go(self, key: tuple[Endpoint, bool]) -> None:
        # Its files' and its streams' mounts are made under locks of their own, and both let go of an
        # older endpoint's.
        held = self._held.pop(key, None)
        if held is None:
            return
        point, process = held
        if process.returncode is None:
            process.send_signal(signal.SIGTERM)
            await process.wait()
        await _unmount(point)
        with suppress(OSError):
            os.rmdir(point)
        for suffix in (".ca.pem", ".cert.pem"):
            with suppress(OSError):
                os.remove(point + suffix)

    async def stop(self) -> None:
        for key in list(self._held):
            await self._let_go(key)


class Staging:
    """One request's paths: its inputs in the mount and its outputs' local places, while it runs."""

    def __init__(self, mounts: Mounts, endpoint: Endpoint, scratch: str):
        self.mounts = mounts
        self.endpoint = endpoint
        self.scratch = scratch
        self.point = ""
        self.inputs: dict[str, str] = {}
        self.outputs: dict[str, str] = {}
        self.dirs: dict[str, str] = {}

    async def prepare(self, body: Any) -> None:
        inputs, outputs, dirs = request_paths(body)
        for index, path in enumerate(dict.fromkeys(_caller_path(p) for p in outputs)):
            local_dir = os.path.join(self.scratch, "out", str(index))
            os.makedirs(local_dir)
            self.outputs[path] = os.path.join(local_dir, posixpath.basename(path))
        for index, path in enumerate(dict.fromkeys(_caller_path(p) for p in dirs)):
            local_dir = os.path.join(self.scratch, "dir", str(index))
            os.makedirs(local_dir)
            self.dirs[path] = local_dir
        paths = list(dict.fromkeys(_caller_path(p) for p in inputs))
        if not (paths or self.outputs or self.dirs):
            return
        started = time.monotonic()
        for attempt in (0, 1):
            self.point = await self.mounts.mount(self.endpoint)
            try:
                for path in paths:
                    await self._look(path)
                    self.inputs[path] = self.point + path
                break
            except EmsError as exc:
                if exc.code is not FILES_UNAVAILABLE or attempt:
                    raise
                await self.mounts.drop(self.endpoint)
        if paths:
            _log(f"{len(paths)} input(s) through the mount of {self.endpoint.name}, in {time.monotonic() - started:.2f} s")

    async def _look(self, path: str) -> None:
        """That an input is there to read, as the caller grants it."""
        try:
            await asyncio.to_thread(os.stat, self.point + path)
        except FileNotFoundError as exc:
            raise EmsError(NOT_FOUND, f"{path}: no such file") from exc
        except PermissionError as exc:
            raise EmsError(PATH_NOT_GRANTED, f"{path}: not granted to this request") from exc
        except OSError as exc:
            raise EmsError(FILES_UNAVAILABLE, f"{path}: {exc}") from exc

    def input(self, path: str) -> str:
        local = self.inputs.get(_caller_path(path))
        if local is None:
            raise EmsError(PATH_NOT_GRANTED, f"{path}: not an input of this request")
        return local

    def output(self, path: str) -> str:
        local = self.outputs.get(_caller_path(path))
        if local is None:
            raise EmsError(PATH_NOT_GRANTED, f"{path}: not an output of this request")
        return local

    def output_dir(self, path: str) -> str:
        local = self.dirs.get(_caller_path(path))
        if local is None:
            raise EmsError(PATH_NOT_GRANTED, f"{path}: not an output directory of this request")
        return local

    async def send_back(self) -> None:
        """Copy what the op made into the mount: each output it wrote, and every file of an output
        directory, which is made there first."""
        sends: list[tuple[str, str]] = [(local, remote) for remote, local in self.outputs.items() if os.path.isfile(local)]
        made = [remote_dir for remote_dir in self.dirs]
        for remote_dir, local_dir in self.dirs.items():
            for name in sorted(os.listdir(local_dir)):
                local = os.path.join(local_dir, name)
                if not name.startswith(".") and os.path.isfile(local):
                    sends.append((local, posixpath.join(remote_dir, name)))
        if not sends:
            return
        started = time.monotonic()
        try:
            for remote_dir in made:
                await asyncio.to_thread(os.makedirs, self.point + remote_dir, exist_ok=True)
            for local, remote in sends:
                await asyncio.to_thread(shutil.copyfile, local, self.point + remote)
        except PermissionError as exc:
            raise EmsError(PATH_NOT_GRANTED, f"{exc.filename}: not granted to this request") from exc
        except OSError as exc:
            raise EmsError(FILES_UNAVAILABLE, f"{self.endpoint.name}: sending an output back: {exc}") from exc
        size = sum(os.path.getsize(local) for local, _remote in sends)
        _log(f"{len(sends)} output(s) to {self.endpoint.name}: {size / 1e6:.1f} MB sent back in {time.monotonic() - started:.2f} s")

    def caller_paths(self, value: Any) -> Any:
        """`value` with every local path of this request's in its caller's spelling."""
        if isinstance(value, str):
            for remote, local in self.outputs.items():
                if value == local:
                    return remote
            for remote, local in self.dirs.items():
                if value == local:
                    return remote
                if value.startswith(local + os.sep):
                    return posixpath.join(remote, value[len(local) + 1 :])
            if self.point and value.startswith(self.point + "/"):
                return value[len(self.point) :]
            return value
        if isinstance(value, list):
            return [self.caller_paths(item) for item in value]
        if isinstance(value, dict):
            return {key: self.caller_paths(item) for key, item in value.items()}
        return value

    def close(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)


# The staging of the request the running task serves.
current: ContextVar[Staging | None] = ContextVar("ems_files_staging", default=None)


def _staging(path: str) -> Staging:
    staged = current.get()
    if not isinstance(path, str) or not path:
        raise invalid("a file path is required")
    if staged is None:
        raise invalid(f"{path}: a request that names files names their endpoint in {HEADER}")
    return staged


async def open_live(mounts: Mounts, endpoint: Endpoint, path: str) -> int:
    """A descriptor reading the caller's name `path` as it comes, for a live stream: opened with
    O_DIRECT, so every read goes to the caller and is answered with what has come, and the kernel's
    page cache, which takes a short read for the end of the file, keeps none of it. The caller
    says such a name never ends. The mount is the one for live streams (`Mounts`), made, or made
    again, as needed; `not_found` or `path_not_granted` when the name is not granted,
    `files_unavailable` when the mount fails."""
    name = _caller_path(path)
    for attempt in (0, 1):
        point = await mounts.mount(endpoint, live=True)
        try:
            return await asyncio.to_thread(os.open, point + name, os.O_RDONLY | os.O_DIRECT)
        except FileNotFoundError as exc:
            raise EmsError(NOT_FOUND, f"{path}: no such name") from exc
        except PermissionError as exc:
            raise EmsError(PATH_NOT_GRANTED, f"{path}: not granted") from exc
        except OSError as exc:
            if attempt:
                raise EmsError(FILES_UNAVAILABLE, f"{path}: {exc}") from exc
            await mounts.drop(endpoint, live=True)
    raise AssertionError("unreachable")


async def open_written(mounts: Mounts, endpoint: Endpoint, path: str) -> int:
    """A descriptor writing the caller's name `path` as the bytes come, for a live stream: its
    writes go to the caller in order, from its start. The mount is made, or made again, as needed;
    `not_found` or `path_not_granted` when the name is not granted to write, `files_unavailable`
    when the mount fails."""
    name = _caller_path(path)
    for attempt in (0, 1):
        point = await mounts.mount(endpoint)
        try:
            return await asyncio.to_thread(os.open, point + name, os.O_WRONLY)
        except FileNotFoundError as exc:
            raise EmsError(NOT_FOUND, f"{path}: no such name") from exc
        except PermissionError as exc:
            raise EmsError(PATH_NOT_GRANTED, f"{path}: not granted to write") from exc
        except OSError as exc:
            if attempt:
                raise EmsError(FILES_UNAVAILABLE, f"{path}: {exc}") from exc
            await mounts.drop(endpoint)
    raise AssertionError("unreachable")


def input(path: str) -> str:  # noqa: A001 - the op's word for it
    """The local path an op reads an input of the running request's at."""
    return _staging(path).input(path)


async def input_live(path: str) -> int:
    """A descriptor reading an input of the running request's that is a live stream, as it comes
    (`open_live`): the caller closes it."""
    staged = _staging(path)
    staged.input(path)
    return await open_live(staged.mounts, staged.endpoint, path)


def output(path: str) -> str:
    """The local path an op writes an output of the running request's to; its directory exists."""
    return _staging(path).output(path)


def output_dir(path: str) -> str:
    """The local directory an op writes an output directory's files into; it exists."""
    return _staging(path).output_dir(path)
