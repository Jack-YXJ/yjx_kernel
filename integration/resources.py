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


def inventory(root, submodules=None):
    """Git tree identity and SHA256 file manifest, without needing a .git directory."""
    root = Path(root)
    submodules = submodules or {}
    records = {}

    def object_id(kind, data):
        return hashlib.sha1(kind + b" " + str(len(data)).encode() + b"\0" + data).digest()

    def tree(directory):
        entries = []
        for path in directory.iterdir():
            name = path.name.encode("utf-8")
            relative = path.relative_to(root).as_posix()
            if relative in submodules:
                spec = submodules[relative]
                if path.is_symlink() or not path.is_dir():
                    raise ValueError("Gitlink must be a real directory: " + relative)
                if spec["materialized"]:
                    actual = inventory(path, spec["submodules"])
                    if actual != {key: spec[key] for key in ("git_tree", "files")}:
                        raise RuntimeError("Materialized submodule changed: " + relative)
                elif any(path.iterdir()):
                    raise RuntimeError("Unmaterialized gitlink contains untracked content: " + relative)
                # A gitlink hashes the pinned commit, not its empty/exported directory.
                # Git sorts mode 160000 as a non-tree entry (no trailing slash).
                entries.append((name, b"160000 " + name + b"\0" + bytes.fromhex(spec["commit"])))
                continue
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

    for relative in submodules:
        parts = PurePosixPath(relative)
        if parts.is_absolute() or ".." in parts.parts or not parts.parts:
            raise ValueError("Invalid gitlink path")
        path = root.joinpath(*parts.parts)
        if path.is_symlink() or not path.is_dir():
            raise RuntimeError("Missing gitlink directory: " + relative)
    tree_id = tree(root).hex()
    return {"git_tree": tree_id, "files": records}


def resource_snapshot(repository, revision, subtree, name, *, depth=0):
    """Read pinned objects, preserving the source's actual submodule coverage.

    Never initialize/fetch in the source. Initialized children are independently
    archived at the gitlink commit; empty uninitialized children stay explicit.
    """
    if depth > 16:
        raise ValueError("Submodule nesting exceeds 16")
    tree_id = git(repository, "rev-parse", revision + (":" + subtree if subtree else "^{tree}"))
    listing = git(repository, "ls-tree", "-rz", tree_id, binary=True)
    children, submodules = [], {}
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        meta, raw_path = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        if mode != "160000":
            continue
        relative = raw_path.decode("utf-8")
        source = repository / subtree / relative
        spec = {"commit": oid, "source_repository": str(source),
                "source_initialized": False, "materialized": False,
                "coverage": "uninitialized_empty_source", "submodules": {},
                "git_tree": None, "files": {}, "archive_sha256": None}
        if source.is_symlink():
            raise ValueError("Source gitlink is a symlink: " + str(source))
        if (source / ".git").exists():
            # git -C in an empty directory otherwise silently resolves its parent.
            if Path(git(source, "rev-parse", "--show-toplevel")).resolve() != source.resolve():
                raise RuntimeError("Source gitlink is not an independent checkout: " + str(source))
            child = resource_snapshot(source, oid, "", name + "/" + relative, depth=depth + 1)
            children.append(child)
            spec.update(source_initialized=True, materialized=True,
                        coverage="pinned_commit_archive", source_head=git(source, "rev-parse", "HEAD"),
                        git_tree=child["git_tree"], archive_sha256=digest(child["wire"]),
                        submodules=child["submodules"])
        elif source.exists() and any(source.iterdir()):
            raise RuntimeError("Uninitialized gitlink has files of unknown provenance: " + str(source))
        submodules[relative] = spec
    # Archive the subtree object directly so every resource has one explicit prefix.
    wire = git(repository, "archive", "--format=tar", "--prefix=" + name + "/", tree_id, binary=True)
    return {"name": name, "source_repository": str(repository), "revision": revision,
            "git_tree": tree_id, "wire": wire, "submodules": submodules, "children": children}


def export_snapshot(snapshot, destination):
    name, wire = snapshot["name"], snapshot["wire"]
    resource_root = destination / name
    with tarfile.open(fileobj=io.BytesIO(wire)) as archive:
        for member in archive.getmembers():
            relative = PurePosixPath(member.name)
            target = destination.joinpath(*relative.parts)
            if (relative.is_absolute() or ".." in relative.parts
                    or not target.is_relative_to(resource_root)):
                raise ValueError("Unsafe path in pinned resource archive")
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
                if not (target.parent / member.linkname).resolve().is_relative_to(resource_root):
                    raise ValueError("Escaping static-resource symlink")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(member.linkname)
            else:
                raise ValueError("Unsupported static-resource archive member")
    for relative in snapshot["submodules"]:
        (resource_root / relative).mkdir(parents=True, exist_ok=True)
    for child in snapshot["children"]:
        exported = export_snapshot(child, destination)
        relative = PurePosixPath(child["name"]).relative_to(name).as_posix()
        snapshot["submodules"][relative].update(files=exported["files"])
    actual = inventory(resource_root, snapshot["submodules"])
    if actual["git_tree"] != snapshot["git_tree"]:
        raise RuntimeError("Resource export differs from Git tree; retained for diagnosis")
    return {"source_repository": snapshot["source_repository"], "revision": snapshot["revision"],
            "archive_sha256": digest(wire), "submodules": snapshot["submodules"], **actual}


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
        snapshot = resource_snapshot(repository, revision, subtree, name)
        if name == "gpu-wiki" and snapshot["git_tree"] != PINS["wiki_tree"]:
            raise RuntimeError("Pinned Wiki tree mismatch")
        archives.append(snapshot)
    destination.mkdir(parents=True)
    manifest = {"schema_version": 2, "pins": PINS, "resources": {}}
    for snapshot in archives:
        manifest["resources"][snapshot["name"]] = export_snapshot(snapshot, destination)
    write_json(destination / "manifest.json", manifest)
    return manifest


def verify(root=ROOT):
    base = Path(root) / "integration/resources"
    manifest = read_json(base / "manifest.json")
    if manifest.get("schema_version") != 2:
        raise RuntimeError("Resource manifest must explicitly track gitlink coverage (schema 2)")
    if manifest["pins"] != PINS or set(manifest["resources"]) != {"gpu-wiki", "triton-reference"}:
        raise RuntimeError("Static resource pins or coverage mismatch")
    for name, expected in manifest["resources"].items():
        actual = inventory(base / name, expected["submodules"])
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
    print({"static_resources": "verified", "trees": {k: v["git_tree"] for k, v in manifest["resources"].items()},
           "submodules": {k: {p: {field: s[field] for field in ("commit", "materialized", "coverage")}
                              for p, s in v["submodules"].items()}
                          for k, v in manifest["resources"].items()}})


if __name__ == "__main__":
    main()
