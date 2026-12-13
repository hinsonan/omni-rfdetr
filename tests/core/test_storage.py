"""Root-scoped path resolution: one directory resolve, one file ``lstat``."""

from __future__ import annotations

import os
import pickle
import tempfile
import unittest
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from unittest.mock import patch

from omni.core.storage import RootResolver, atomic_copy, safe_path


class AtomicCopyTest(unittest.TestCase):
    def test_atomic_copy_copies_bytes_and_leaves_no_temporary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.bin"
            source.write_bytes(b"rollback state")
            destination = Path(directory) / "new" / "state.bin"
            atomic_copy(source, destination)
            self.assertEqual(destination.read_bytes(), b"rollback state")
            self.assertEqual(list(destination.parent.glob(f"{destination.name}.*.tmp")), [])


class RootResolverTest(unittest.TestCase):
    def test_pooled_warm_resolves_every_parent_directory(self) -> None:
        relatives = []
        for directory in range(4):
            (self.images / f"d{directory}").mkdir()
            for index in range(3):
                relative = f"d{directory}/{index}.jpg"
                (self.images / relative).write_bytes(b"x")
                relatives.append(relative)
        with (
            patch("omni.core.storage._PARALLEL_WARM", 1),
            patch.dict(os.environ, {"OMNI_SCAN_THREADS": "2"}),
        ):
            resolver = RootResolver(self.images, relatives)
        for relative in relatives:
            self.assertEqual(resolver.stat(relative).st_size, 1)

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-resolver-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = self.root / "images"
        (self.images / "a" / "b").mkdir(parents=True)
        self.file = self.images / "a" / "b" / "one.jpg"
        self.file.write_bytes(b"hello")

    def test_stat_returns_size_and_mtime_for_a_nested_file(self) -> None:
        resolver = RootResolver(self.images)
        info = resolver.stat("a/b/one.jpg")
        self.assertTrue(S_ISREG(info.st_mode))
        self.assertEqual(info.st_size, 5)
        self.assertEqual(info.st_mtime_ns, self.file.stat().st_mtime_ns)

    def test_each_parent_directory_is_resolved_once(self) -> None:
        relatives = [f"a/b/{index}.jpg" for index in range(20)]
        for relative in relatives:
            (self.images / relative).write_bytes(b"x")
        real_resolve = Path.resolve
        calls: list[str] = []

        def counted(path: Path, *args: object, **kwargs: object) -> Path:
            calls.append(path.as_posix())
            return real_resolve(path, *args, **kwargs)  # type: ignore[arg-type]

        with patch.object(Path, "resolve", counted):
            resolver = RootResolver(self.images, relatives)
        self.assertEqual(calls.count((self.images / "a/b").as_posix()), 1)
        self.assertFalse(any(call.endswith(".jpg") for call in calls))
        with patch.object(Path, "resolve", side_effect=AssertionError("parent not cached")):
            for relative in relatives:
                resolver.stat(relative)

    def test_a_symlink_inside_the_root_is_followed(self) -> None:
        link = self.images / "link.jpg"
        link.symlink_to(self.file)
        resolver = RootResolver(self.images)
        self.assertEqual(resolver.stat("link.jpg").st_size, 5)

    def test_a_symlink_escaping_the_root_is_rejected(self) -> None:
        outside = self.root / "outside.jpg"
        outside.write_bytes(b"outside")
        link = self.images / "escape.jpg"
        link.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "escapes its root"):
            RootResolver(self.images).stat("escape.jpg")

    def test_unsafe_paths_are_rejected_before_any_io(self) -> None:
        resolver = RootResolver(self.images)
        for unsafe in ("../outside.jpg", "/absolute.jpg", "a\\b.jpg", "", "."):
            with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
                resolver.stat(unsafe)

    def test_missing_file_and_directory_are_reported_as_oserrors(self) -> None:
        resolver = RootResolver(self.images)
        with self.assertRaises(FileNotFoundError):
            resolver.stat("a/b/missing.jpg")
        with self.assertRaises(OSError):
            resolver.stat("missing/dir/one.jpg")

    def test_a_directory_stat_is_returned_for_the_caller_to_reject(self) -> None:
        info = RootResolver(self.images).stat("a/b")
        self.assertTrue(S_ISDIR(info.st_mode))

    def test_valid_paths_resolve_to_the_same_target_as_safe_path(self) -> None:
        resolver = RootResolver(self.images)
        target = self.images / "a/b/one.jpg"
        self.assertEqual(resolver.stat("a/b/one.jpg").st_ino, target.stat().st_ino)
        self.assertEqual(safe_path(self.images, "a/b/one.jpg"), target)

    def test_warming_accepts_an_iterator_of_relatives(self) -> None:
        resolver = RootResolver(self.images, (relative for relative in ["a/b/one.jpg"]))
        self.assertEqual(resolver.stat("a/b/one.jpg").st_size, 5)
        self.assertEqual(os.path.basename(str(resolver.root)), "images")

    def test_a_symlink_loop_is_reported_as_an_unsafe_path(self) -> None:
        (self.images / "loop-a.jpg").symlink_to("loop-b.jpg")
        (self.images / "loop-b.jpg").symlink_to("loop-a.jpg")
        with self.assertRaisesRegex(ValueError, "symlink loop"):
            RootResolver(self.images).stat("loop-a.jpg")

    def test_a_resolver_survives_pickling_without_its_lock(self) -> None:
        resolver = RootResolver(self.images)
        clone = pickle.loads(pickle.dumps(resolver))
        self.assertEqual(clone.stat("a/b/one.jpg").st_size, 5)
        self.assertEqual(clone.root, resolver.root)


if __name__ == "__main__":
    unittest.main()
