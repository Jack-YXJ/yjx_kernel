"""Export only pinned static Git resources. Never read runs or working-tree history."""
from __future__ import annotations

import argparse
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from .common import ROOT, TEAM, PINS, confined, digest, read_json, write_json


def git(directory, *args, binary=False):
    result = subprocess.run(["git", "-C", str(directory), *args], check=True,
                            capture_output=True, timeout=120)
    return result.stdout if binary else result.stdout.decode().strip()


def inventory(root):
    """Git tree identity and SHA256 file manifest, without needing a .git directory."""
    root = Path(root)
    records = {}

    def object_id(kind, data):
        return hashlib.sha1(kind + b" " + str(len(data)).encode() + b"\0" + data).digest()

    def tree(directory):
        entries = []
        for path in directory.iterdir():
            name = path.name.encode("utf-8")
            if path.is_symlink():
                target = os.readlink(path)
                if Path(target).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Static resource symlink escapes its own tree")
                data, mode = os.fsencode(target), b"120000"
                oid = object_id(b"blob", data)
            elif path.is_dir():
                mode, oid = b"40000", tree(path)
                entries.append((name + b"/", mode + b" " + name + b"\0" + oid))
                continue
            elif path.is_file():
                data = path.read_bytes()
                mode = b"100755" if path.stat().st_mode & 0o111 else b"100644"
                oid = object_id(b"blob", data)
            else:
                raise ValueError("Unsupported static resource file type")
            records[path.relative_to(root).as_posix()] = {"mode": mode.decode(), "sha256": digest(data)}
            entries.append((name, mode + b" " + name + b"\0" + oid))
        return object_id(b"tree", b"".join(data for _, data in sorted(entries)))

    tree_id = tree(root).hex()
    return {"git_tree": tree_id, "files": records}


def prepare(root=ROOT):
    root = Path(root).resolve()
    destination = confined(root / "integration/resources", root)
    if destination.exists():
        raise FileExistsError("Resource destination already exists; inspect it, do not overwrite")
    source_atrex = TEAM / "third_party/atrex-kernel-agent"
    specs = [("gpu-wiki", source_atrex, PINS["atrex_commit"], "gpu-wiki"),
             ("triton-reference", source_atrex / "reference-projects/triton", PINS["triton_commit"], "")]
    # Resolve/read both archives before creating destination; source trees stay read-only.
    archives = []
    for name, repository, revision, subtree in specs:
        tree_id = git(repository, "rev-parse", revision + (":" + subtree if subtree else "^{tree}"))
        if name == "gpu-wiki" and tree_id != PINS["wiki_tree"]:
            raise RuntimeError("Pinned Wiki tree mismatch")
        listing = git(repository, "ls-tree", "-r", revision, *([subtree] if subtree else []))
        if any(line.startswith("160000 ") for line in listing.splitlines()):
            raise RuntimeError("Static resource contains submodules; explicit resource pinning is required")
        args = ["archive", "--format=tar"]
        if not subtree:
            args.append("--prefix=" + name + "/")
        wire = git(repository, *args, revision, *([subtree] if subtree else []), binary=True)
        archives.append((name, repository, revision, tree_id, wire))
    destination.mkdir(parents=True)
    manifest = {"schema_version": 1, "pins": PINS, "resources": {}}
    for name, repository, revision, tree_id, wire in archives:
        with tarfile.open(fileobj=io.BytesIO(wire)) as archive:
            for member in archive.getmembers():
                relative = PurePosixPath(member.name)
                if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != name:
                    raise ValueError("Unsafe path in pinned resource archive")
                target = destination.joinpath(*relative.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    confined(target, destination)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source:
                        target.write_bytes(source.read())
                    target.chmod(member.mode & 0o777)
                elif member.issym():
                    if PurePosixPath(member.linkname).is_absolute():
                        raise ValueError("Absolute static-resource symlink")
                    link_target = (target.parent / member.linkname).resolve()
                    if not link_target.is_relative_to(destination / name):
                        raise ValueError("Escaping static-resource symlink")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(member.linkname)
                else:
                    raise ValueError("Unsupported static-resource archive member")
        actual = inventory(destination / name)
        if actual["git_tree"] != tree_id:
            raise RuntimeError("Resource export differs from Git tree; retained for diagnosis")
        manifest["resources"][name] = {"source_repository": str(repository), "revision": revision,
            "archive_sha256": digest(wire), **actual}
    write_json(destination / "manifest.json", manifest)
    return manifest


def verify(root=ROOT):
    base = Path(root) / "integration/resources"
    manifest = read_json(base / "manifest.json")
    if manifest["pins"] != PINS or set(manifest["resources"]) != {"gpu-wiki", "triton-reference"}:
        raise RuntimeError("Static resource pins or coverage mismatch")
    for name, expected in manifest["resources"].items():
        actual = inventory(base / name)
        if actual != {key: expected[key] for key in ("git_tree", "files")}:
            raise RuntimeError("Static resource changed: " + name)
    if manifest["resources"]["gpu-wiki"]["git_tree"] != PINS["wiki_tree"]:
        raise RuntimeError("Wiki tree mismatch")
    for name in ("tools/query_nl.py", "tools/query_wiki.py", "tools/query_hardware.py",
                 "kernel_wiki/records/index.json", "hardware_wiki/records/index.json"):
        if not (base / "gpu-wiki" / name).is_file():
            raise RuntimeError("Missing complete static Wiki: " + name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    manifest = prepare() if args.prepare else verify()
    print({"static_resources": "verified", "trees": {k: v["git_tree"] for k, v in manifest["resources"].items()}})


if __name__ == "__main__":
    main()
