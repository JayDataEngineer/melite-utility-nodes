#!/usr/bin/env python3
"""The pass seam's unit tests (F41): MeliteBoundary is the merged
plan's in-graph eviction seat — a wildcard passthrough spliced ONTO
the stage-A → stage-B tensor wire so the eviction is output-reachable.

Weight-free: comfy.model_management and torch are stubbed for the
TEST'S LIFETIME (the eviction body imports them at call time), and
folder_paths is stubbed like the sibling unit tests. The laws judged
here are the seat's own — passthrough identity (the seam tensor is
returned untouched, never copied or re-wrapped), the eviction rides
the shared _release_memory() (unload_all_models only when asked,
soft_empty_cache always), the token semantics of ``after``/``after_out``,
the mapping registration (the merge addresses the class by its
mapping key), and the MeliteUnload regression arm (the refactored
film tail keeps its exact shape and token).
"""

import importlib.util
import logging
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class _FolderPaths(types.SimpleNamespace):
    pass


def _install_folder_paths(output_dir: str):
    """Stub ComfyUI's folder_paths for the TEST'S LIFETIME — the
    resolution helpers import it at call time, not load time."""
    stub = _FolderPaths()
    stub.get_output_directory = lambda: output_dir
    prior = sys.modules.get("folder_paths")
    sys.modules["folder_paths"] = stub
    return prior


class _TorchStub(types.SimpleNamespace):
    """No CUDA seat: _free_gb() answers None and the receipt logs the
    no-CUDA voice — the eviction calls themselves are the law here."""

    @staticmethod
    def cuda():
        return types.SimpleNamespace(is_available=lambda: False)


class _MMStub:
    """comfy.model_management recorder — the eviction's two calls."""

    def __init__(self):
        self.unloads = 0
        self.softs = 0

    def unload_all_models(self):
        self.unloads += 1

    def soft_empty_cache(self):
        self.softs += 1


def _install_engine_stubs():
    """Stub torch + comfy.model_management; returns (mm, restore)."""
    mm = _MMStub()
    comfy_pkg = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.unload_all_models = mm.unload_all_models
    mm_mod.soft_empty_cache = mm.soft_empty_cache
    comfy_pkg.model_management = mm_mod
    prior = {
        name: sys.modules.get(name)
        for name in ("torch", "comfy", "comfy.model_management")
    }
    sys.modules["torch"] = _TorchStub()
    sys.modules["comfy"] = comfy_pkg
    sys.modules["comfy.model_management"] = mm_mod
    return mm, (prior,)


def _restore_engine_stubs(restore):
    (prior,) = restore
    for name, mod in prior.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod


def _load_nodes():
    spec = importlib.util.spec_from_file_location(
        "melite_utility_boundary_test", ROOT / "nodes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BoundaryUnitTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._prior_fp = _install_folder_paths(self._tmp.name)
        self.mm, self._restore = _install_engine_stubs()
        self.nodes = _load_nodes()
        self._log_handler = _LogCapture()
        self._prior_log_level = self.nodes.log.level
        self.nodes.log.setLevel(logging.INFO)
        self.nodes.log.addHandler(self._log_handler)

    def tearDown(self):
        self.nodes.log.removeHandler(self._log_handler)
        self.nodes.log.setLevel(self._prior_log_level)
        _restore_engine_stubs(self._restore)
        if self._prior_fp is None:
            sys.modules.pop("folder_paths", None)
        else:
            sys.modules["folder_paths"] = self._prior_fp
        self._tmp.cleanup()

    # ── passthrough identity ────────────────────────────────────────
    def test_through_returns_input_untouched(self):
        sentinel = {"tensor": [1, 2, 3]}
        through, _token = self.nodes.MeliteBoundary().boundary(
            unload_models=False, through=sentinel)
        self.assertIs(through, sentinel,
                      "the seam tensor must ride untouched — a copy "
                      "would break the in-graph tensor handoff")

    def test_through_defaults_to_none_when_absent(self):
        through, token = self.nodes.MeliteBoundary().boundary(
            unload_models=False)
        self.assertIsNone(through)
        self.assertEqual(token, "melite-film-boundary")

    # ── token semantics ─────────────────────────────────────────────
    def test_after_token_rides_verbatim(self):
        _through, token = self.nodes.MeliteBoundary().boundary(
            unload_models=False, after="prior-boundary-token")
        self.assertEqual(token, "prior-boundary-token")

    def test_blank_after_falls_back_to_the_constant(self):
        for blank in (None, "", "   "):
            _through, token = self.nodes.MeliteBoundary().boundary(
                unload_models=False, after=blank)
            self.assertEqual(
                token, "melite-film-boundary",
                f"after={blank!r} must fall back to the constant token")

    # ── the eviction (the seat's whole point) ───────────────────────
    def test_soft_cache_always_unload_only_when_asked(self):
        node = self.nodes.MeliteBoundary()
        node.boundary(unload_models=False)
        self.assertEqual(self.mm.softs, 1)
        self.assertEqual(self.mm.unloads, 0)
        node.boundary(unload_models=True)
        self.assertEqual(self.mm.softs, 2)
        self.assertEqual(self.mm.unloads, 1,
                         "unload_models=True must fire unload_all_models")

    def test_receipt_log_names_the_seat(self):
        self.nodes.MeliteBoundary().boundary(unload_models=False)
        joined = "\n".join(self._log_handler.lines)
        self.assertIn("MeliteBoundary: boundary passed", joined)

    # ── the registration (the merge addresses the mapping key) ──────
    def test_boundary_is_registered_with_its_declared_shape(self):
        self.assertIn("MeliteBoundary", self.nodes.NODE_CLASS_MAPPINGS,
                      "the pass seam must register under its mapping "
                      "key — the merge splices class_type MeliteBoundary")
        self.assertIn("MeliteBoundary",
                      self.nodes.NODE_DISPLAY_NAME_MAPPINGS)
        shape = self.nodes.MeliteBoundary.INPUT_TYPES()
        self.assertEqual(
            shape["required"]["unload_models"][0], "BOOLEAN")
        self.assertEqual(
            shape["required"]["unload_models"][1]["default"], False,
            "the knob defaults false — soft cache only, the film "
            "path's own default")
        self.assertEqual(shape["optional"]["through"][0], "*",
                         "wildcard — the merge plane is type-blind")
        self.assertEqual(shape["optional"]["after"][0], "STRING")
        self.assertEqual(
            self.nodes.MeliteBoundary.RETURN_TYPES, ("*", "STRING"))
        self.assertEqual(
            self.nodes.MeliteBoundary.RETURN_NAMES,
            ("through", "after_out"))

    # ── the MeliteUnload regression (the factored film tail) ────────
    def test_film_tail_unchanged_shape_token_and_eviction(self):
        node = self.nodes.MeliteUnload()
        self.assertEqual(
            self.nodes.MeliteUnload.RETURN_TYPES, ("STRING",),
            "the film tail's output shape is frozen — every existing "
            "film graph keeps it byte-for-byte")
        token, = node.unload(unload_models=True, after="ignored",
                             video=None)
        self.assertEqual(token, "melite-film-boundary")
        self.assertEqual(self.mm.unloads, 1)
        self.assertEqual(self.mm.softs, 1)
        joined = "\n".join(self._log_handler.lines)
        self.assertIn("MeliteUnload: boundary passed", joined,
                      "the film tail's receipt keeps its own name — "
                      "the shared helper parameterizes the seat")


class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


if __name__ == "__main__":
    _ = os  # keep the sibling tests' import shape
    unittest.main()
