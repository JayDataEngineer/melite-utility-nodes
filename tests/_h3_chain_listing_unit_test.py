#!/usr/bin/env python3
"""The chain-store listing routes' unit tests (the F19 deferred-upscale
discovery seat, 2026-11-12): a run name resolves to each scene's saved
revision ids, newest last — the selection headless graphs need before a
MiniMaxH3ChainCheckpointManager can claim a lineage.

Weight-free: folder_paths is stubbed to a temp output dir; the laws
judged here are the listing's own — revision grammar (clip_%04d.<rev32>
only, newest by mtime wins), contiguous scene enumeration, the loud
empty-run 404 naming live alternatives, and the bare-query 400.
"""

import importlib.util
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class _FolderPaths(types.SimpleNamespace):
    pass


def _install_folder_paths(output_dir: str):
    """Stub ComfyUI's folder_paths for the TEST'S LIFETIME — the
    listing helpers import it at call time, not load time."""
    stub = _FolderPaths()
    stub.get_output_directory = lambda: output_dir
    prior = sys.modules.get("folder_paths")
    sys.modules["folder_paths"] = stub
    return prior


def _load_nodes():
    spec = importlib.util.spec_from_file_location(
        "melite_utility_chains_test", ROOT / "nodes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Request(types.SimpleNamespace):
    pass


def _write_marker(out, run):
    """The pack family's own layout marker (chain_layout.py's _layout:
    format h3_directory_layout, version 1) — what every real chain
    the Context-Loop pack writes carries at <run>/.h3/layout.json."""
    marker = os.path.join(out, "h3_chains", run, ".h3", "layout.json")
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump({"format": "h3_directory_layout", "version": 1}, handle)
    return marker


def _checkpoint(root, run, scene, revision, mtime=None, legacy=False):
    """One scene-revision sidecar in the run's own state root —
    organized <run>/.h3/checkpoints/ when the writer's marker is
    present (every real chain the pack writes), the legacy
    <run>/checkpoints/ tree only when legacy=True.
    """
    state = ".h3" if not legacy else None
    parts = [root, "h3_chains", run] + ([state] if state else []) + ["checkpoints"]
    path = os.path.join(*parts, f"clip_{scene:04d}.{revision}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"{}")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


_REV_A = "a" * 32
_REV_B = "b" * 32


class ChainStoreListingUnitTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = self._tmp.name
        self._prior = _install_folder_paths(self.out)
        self.nodes = _load_nodes()
        # the layout every real chain the writer pack produces: the
        # organized tree (marker + .h3/checkpoints/) — the burn's
        # own shape (qa8 F35: the store's 14 real runs all carry
        # .h3/checkpoints/ and no top-level checkpoints/)
        _write_marker(self.out, "run_alpha")
        _checkpoint(self.out, "run_alpha", 1, _REV_A, mtime=100.0)
        _checkpoint(self.out, "run_alpha", 2, _REV_B, mtime=100.0)
        # a legacy sibling (no marker, legacy checkpoints/ tree) —
        # the dual law keeps reading it
        _checkpoint(self.out, "run_legacy", 1, _REV_A, mtime=100.0,
                    legacy=True)
        # noise the listing must ignore
        junk_dir = os.path.join(self.out, "h3_chains", "run_alpha",
                                ".h3", "checkpoints")
        for name in ("clip_1.not-a-rev.json", "clip_0009."
                     + _REV_A + ".txt", "notes.md",
                     "clip_0003.short.json"):
            with open(os.path.join(junk_dir, name), "wb") as handle:
                handle.write(b"")
        # a sibling run: present but EMPTY of checkpoints — not offered
        os.makedirs(os.path.join(self.out, "h3_chains", "run_empty"))

    def tearDown(self):
        if self._prior is None:
            sys.modules.pop("folder_paths", None)
        else:
            sys.modules["folder_paths"] = self._prior
        self._tmp.cleanup()

    def _body(self, response):
        return json.loads(response.text)

    def test_runs_listing_offers_only_runs_with_checkpoints(self):
        listing = self._body(self.nodes._h3_chain_runs_command(_Request()))
        self.assertEqual([r["run_name"] for r in listing["runs"]],
                         ["run_alpha", "run_legacy"])
        self.assertEqual(listing["runs"][0]["scenes"], 2)

    def test_organized_run_reads_through_the_h3_state_root(self):
        # the layout-law arm (F35): run_alpha's sidecars live ONLY
        # under .h3/ — a reader of the legacy tree alone would offer
        # it as holding no scenes and refuse every upscale press
        listing = self._body(
            self.nodes._h3_chain_checkpoints_command(
                _Request(query={"run": "run_alpha"})))
        self.assertEqual(listing["run_name"], "run_alpha")
        self.assertEqual([s["scene"] for s in listing["scenes"]], [1, 2])
        self.assertEqual(listing["scenes"][0]["latest"], _REV_A)

    def test_legacy_run_without_a_marker_still_reads(self):
        listing = self._body(
            self.nodes._h3_chain_checkpoints_command(
                _Request(query={"run": "run_legacy"})))
        self.assertEqual(listing["run_name"], "run_legacy")
        self.assertEqual(len(listing["scenes"]), 1)

    def test_checkpoints_enumerate_revisions_newest_last(self):
        # a second revision for scene 1, saved LATER — newest wins `latest`
        time.sleep(0.01)
        newer = "c" * 32
        _checkpoint(self.out, "run_alpha", 1, newer, mtime=time.time())
        listing = self._body(
            self.nodes._h3_chain_checkpoints_command(
                _Request(query={"run": "run_alpha"})))
        self.assertEqual(listing["run_name"], "run_alpha")
        self.assertEqual(
            listing["scenes"],
            [
                {"scene": 1, "revisions": [_REV_A, newer], "latest": newer,
                 "manifest_readable": True},
                {"scene": 2, "revisions": [_REV_B], "latest": _REV_B,
                 "manifest_readable": True},
            ],
        )

    def test_unreadable_latest_manifest_is_flagged_not_offered_silent(self):
        # the F35 arm: the revision grammar proves a file exists, never
        # that it READS — the burn's upscale press died pathless inside
        # the manager on a 0-byte scene manifest this listing still
        # offered. The row now carries manifest_readable: False so the
        # consumer refuses in words before the engine does.
        latest = "d" * 32
        path = _checkpoint(self.out, "run_alpha", 2, latest,
                           mtime=time.time())
        with open(path, "wb") as handle:
            handle.write(b"")  # 0 bytes — the burn's empty write
        listing = self._body(
            self.nodes._h3_chain_checkpoints_command(
                _Request(query={"run": "run_alpha"})))
        rows = {s["scene"]: s for s in listing["scenes"]}
        self.assertFalse(rows[2]["manifest_readable"])
        self.assertTrue(rows[1]["manifest_readable"])

    def test_unknown_run_refuses_loud_naming_live_runs(self):
        response = self.nodes._h3_chain_checkpoints_command(
            _Request(query={"run": "run_ghost"}))
        self.assertEqual(response.status, 404)
        body = self._body(response)
        self.assertIn("run_ghost", body["error"])
        self.assertEqual(body["runs"], ["run_alpha", "run_legacy"])

    def test_missing_run_query_is_a_400(self):
        response = self.nodes._h3_chain_checkpoints_command(
            _Request(query={}))
        self.assertEqual(response.status, 400)
        self.assertIn("run", self._body(response)["error"])


if __name__ == "__main__":
    unittest.main()
