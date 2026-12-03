"""Build a traceable local dependency patch; preserve all kernel runtime files."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "5.1.0.0+fastapi1204"
SOURCE = ROOT / "wheels/isaacsim_kernel-5.1.0.0-cp311-none-win_amd64.whl"
TARGET = ROOT / f"wheels/isaacsim_kernel-{VERSION}-cp311-none-win_amd64.whl"
OLD_INFO = "isaacsim_kernel-5.1.0.0.dist-info/"
NEW_INFO = f"isaacsim_kernel-{VERSION}.dist-info/"

records = []
runtime_files = 0
with zipfile.ZipFile(SOURCE) as source, zipfile.ZipFile(
    TARGET, "w", compression=zipfile.ZIP_DEFLATED
) as target:
    for entry in source.infolist():
        name = entry.filename
        if name in (OLD_INFO + "RECORD", OLD_INFO + "RECORD.jws", OLD_INFO + "RECORD.p7s"):
            continue
        data = source.read(name)
        if name == OLD_INFO + "METADATA":
            metadata = data.decode("utf-8").replace("\r\n", "\n")
            assert metadata.count("Version: 5.1.0.0\n") == 1
            assert metadata.count("Requires-Dist: fastapi==0.115.7\n") == 1
            metadata = metadata.replace("Version: 5.1.0.0\n", f"Version: {VERSION}\n")
            metadata = metadata.replace(
                "Requires-Dist: fastapi==0.115.7\n",
                "Requires-Dist: fastapi==0.120.4\n",
            )
            data = metadata.encode("utf-8")
        if name.startswith(OLD_INFO):
            name = NEW_INFO + name[len(OLD_INFO):]
        else:
            runtime_files += 1
        target.writestr(name, data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        records.append((name, "sha256=" + digest, str(len(data))))
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(records)
    writer.writerow((NEW_INFO + "RECORD", "", ""))
    target.writestr(NEW_INFO + "RECORD", buffer.getvalue())

# Confirm that the patch did not alter any runtime file.
with zipfile.ZipFile(SOURCE) as source, zipfile.ZipFile(TARGET) as target:
    for name in source.namelist():
        if not name.startswith(OLD_INFO):
            assert source.read(name) == target.read(name), name

manifest = {
    "source": SOURCE.name,
    "source_sha256": hashlib.file_digest(SOURCE.open("rb"), "sha256").hexdigest(),
    "patched": TARGET.name,
    "patched_sha256": hashlib.file_digest(TARGET.open("rb"), "sha256").hexdigest(),
    "changes": ["Local version identifier", "FastAPI requirement: 0.115.7 -> 0.120.4"],
    "unchanged_runtime_files": runtime_files,
    "upstream_issue": "https://github.com/isaac-sim/IsaacLab/issues/4145",
    "support": "Local compatibility patch, not an NVIDIA release",
}
(ROOT / "logs/kernel-compat-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
