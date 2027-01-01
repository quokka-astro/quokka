"""Store the generated self-force table headers in one compressed archive.

The headers are long lists of numbers, so the repository holds them only as
src/gravity/self_force_tables.tar.gz.  CMake unpacks the archive into the build directory (see
src/CMakeLists.txt).  To read them: tar xzf src/gravity/self_force_tables.tar.gz -C <directory>
"""

import gzip
import io
import os
import tarfile

ARCHIVE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "gravity", "self_force_tables.tar.gz")


def write_table(name, text):
    """Add or replace the header `name` in the archive, keeping the others."""
    members = {}
    if os.path.exists(ARCHIVE):
        with tarfile.open(ARCHIVE, "r:gz") as tar:
            members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    members[name] = text.encode()

    # No timestamps or owners, so that the same tables always give the same archive.
    with open(ARCHIVE, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for key in sorted(members):
                info = tarfile.TarInfo(key)
                info.size = len(members[key])
                tar.addfile(info, io.BytesIO(members[key]))
    print(f"wrote {name} to {ARCHIVE}")
