"""Reuse exported tagged models and safely share resident native workspaces.

Prepared model text uses the common persistent YE3T artifact store. Native
pointers stay process-local. Each resident handle has a lock because its C++
evaluator owns mutable scratch arrays; callers keep separate neighbor lists.
"""

from collections import OrderedDict
import base64
import ctypes
import gzip
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import weakref

from ye3t.cache import YE3TArtifactStore


_HANDLES = OrderedDict()
_FILE_DIGESTS = OrderedDict()
_LOCK = threading.RLock()
_MAX_HANDLES = 4


def _file_digest(path):
    """Reuse a digest while the file's operating-system identity is unchanged."""
    path = Path(path).resolve()
    stat = path.stat()
    identity = (str(path), stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns)
    cached = _FILE_DIGESTS.pop(identity, None)
    if cached is None:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        cached = digest.digest()
    _FILE_DIGESTS[identity] = cached
    while len(_FILE_DIGESTS) > 16:
        _FILE_DIGESTS.popitem(last=False)
    return cached


def prepared_tagged_model(model):
    """Return cached native model text, including the current readout."""
    from .tagged_cauchy_image import export_tagged_cauchy_image_model, _payload_hash

    evaluator = model.evaluator
    # Evaluator construction already accepts and owns these immutable records.
    # Only the readout and physical model additions can change during fitting.
    request = {
        "compiler": evaluator.compiled.self_hash,
        "source": evaluator.source_plan["source_plan_hash"],
        "program": evaluator.program["program_hash"],
        "species": list(model.species_order),
        "beta": {name: model.beta_by_species[name].detach().cpu().tolist()
                 for name in model.species_order},
        "offsets": dict(model.offsets),
        "references": model.reference_terms,
        "fit_metadata": getattr(model, "fit_metadata", {}),
    }
    if getattr(model, "support_groups", ()):
        request["support_groups"] = model.support_groups

    def build():
        with tempfile.TemporaryDirectory(prefix="ye3t_native_export_") as directory:
            path = Path(directory) / "model.json"
            export_tagged_cauchy_image_model(path, model)
            # Keep native JSON opaque. Encoding a multi-megabyte JSON document
            # as another JSON string caused repeated escaping, hashing and
            # large temporary copies on every persistent-cache hit.
            return {"encoding": "gzip_base64_utf8_v1", "data": base64.b64encode(
                gzip.compress(path.read_bytes(), compresslevel=3, mtime=0)).decode("ascii")}

    # TODO(validation-terminology): migrate the store's serialized certificate
    # field with its reader compatibility policy; this is a validation record.
    resolved = YE3TArtifactStore(mode=getattr(evaluator, "native_cache_mode", None)).resolve(
        "tagged_native_model", "ye3t_prepared_tagged_model_v3",
        {"model_content": _payload_hash(request)}, build,
        certificate={"passed": True, "checks": {"compiler_identity": True}},
        required_certificate_checks=("compiler_identity",))
    payload = resolved["payload"]
    if payload.get("encoding") != "gzip_base64_utf8_v1":
        raise ValueError("Unsupported prepared native model encoding.")
    text = gzip.decompress(base64.b64decode(payload["data"], validate=True)).decode("utf-8")
    return text, resolved["status"]


class _ResidentHandle:
    def __init__(self, library, path, automatic):
        error = ctypes.create_string_buffer(2048)
        self.handle = library.ye3t_tagged_open(os.fsencode(path), automatic, error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        self.lock = threading.RLock()
        self.policy = library.ye3t_tagged_selected_policy(self.handle).decode("ascii")
        self._finalizer = weakref.finalize(self, library.ye3t_tagged_close, self.handle)


def resident_tagged_handle(library, path, automatic, *, reusable=True, cache_mode=None):
    """Share an exact file/library/policy match; live owners survive eviction.

    Composite artifacts have external dependencies and are excluded by callers.
    Including PID prevents using a parent's cached workspace after fork.
    """
    mode = cache_mode if cache_mode is not None else os.environ.get("YE3T_CACHE_MODE")
    if not reusable or mode in {"off", "rebuild", "refresh"}:
        return _ResidentHandle(library, path, automatic), False
    binary = Path(library._name).resolve()
    stat = binary.stat() if binary.is_file() else None
    binary_identity = ((str(binary), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                       if stat is not None else (library._name, library._handle))
    with _LOCK:
        key = (os.getpid(), binary_identity, automatic, _file_digest(path))
        resident = _HANDLES.pop(key, None)
        hit = resident is not None
        if resident is None:
            resident = _ResidentHandle(library, path, automatic)
            if (hasattr(library, "ye3t_tagged_has_ordinary_backbone") and
                    library.ye3t_tagged_has_ordinary_backbone(resident.handle)):
                return resident, False
        _HANDLES[key] = resident
        while len(_HANDLES) > _MAX_HANDLES:
            _HANDLES.popitem(last=False)
        return resident, hit
