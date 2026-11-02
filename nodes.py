"""Tech Noir utility nodes — GLB preview, typed GLB loader, typed model dirs.

Design rationale:

  GLBPreview   — ComfyUI-3D-Pack's viewer hooks into OUTPUT_NODE ui data
    under the key ``three_model``. But most GLB-producing nodes in our
    pipeline (Trellis, AniGen, composite_character) either aren't
    OUTPUT_NODEs or produce a STRING path that isn't in ComfyUI's
    output/ directory. GLBPreview bridges this gap: point it at any GLB
    path, and it will (a) symlink/copy the file into output/ if it lives
    elsewhere, and (b) emit the three_model UI data the viewer needs.

  GLBLoader    — ComfyUI's native loaders (CheckpointLoaderSimple,
    VAELoader, etc.) use ``folder_paths.get_filename_list()`` to populate
    a COMBO dropdown instead of forcing users to type paths. GLBLoader
    applies the same pattern to GLB files in the input/ directory. The
    output type is STRING (not a new custom type) so it drops into ANY
    existing glb_path input without graph changes.

  TypedModelDir — same idea but for directory roots. AnigenLoader's
    ``ckpt_root`` is a raw STRING path input. TypedModelDir lists
    subdirectories of a configured root, returning a STRING path.
    Used as a drop-in replacement for raw STRING ckpt_root.
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Any

log = logging.getLogger(__name__)

# ── GLB file extensions we recognize ──────────────────────────────────
_GLB_EXTS = (".glb", ".gltf", ".obj", ".stl", ".fbx")
# Cap symlink/copy size at 500 MB — anything bigger is likely a mistake.
_MAX_COPY_BYTES = 500 * 1024 * 1024


def _list_glb_files(directory: str) -> list[str]:
    """List GLB-compatible files in a directory, sorted alphabetically."""
    if not os.path.isdir(directory):
        return []
    files = []
    for name in sorted(os.listdir(directory)):
        if name.lower().endswith(_GLB_EXTS):
            files.append(name)
    return files


def _list_subdirs(directory: str) -> list[str]:
    """List immediate subdirectories of a directory, sorted.

    Hidden entries (dotfiles, e.g. ``.cache``) are excluded so model
    dropdowns don't surface noise.
    """
    if not os.path.isdir(directory):
        return []
    return sorted(
        name for name in os.listdir(directory)
        if not name.startswith(".")
        and os.path.isdir(os.path.join(directory, name))
    )


def _ensure_in_output(glb_path: str) -> tuple[str, str, str]:
    """Ensure a GLB file is inside ComfyUI's output directory.

    Returns ``(filename, subfolder, type)`` for the three_model UI data.

    If the file is already in output/, returns its relative position.
    If it's elsewhere (input/, a state output tree), creates a symlink in
    output/ so /view can serve it. Falls back to copy if symlink fails
    (cross-device) and the file is under _MAX_COPY_BYTES.

    Raises FileNotFoundError if the path doesn't exist.
    """
    import folder_paths  # ComfyUI core — available at runtime

    if not glb_path or not glb_path.strip():
        raise ValueError("GLB path is empty")

    src = os.path.abspath(glb_path.strip())
    if not os.path.isfile(src):
        # Try resolving relative to input/ and output/ first.
        for d in (folder_paths.get_input_directory(), folder_paths.get_output_directory()):
            candidate = os.path.join(d, glb_path)
            if os.path.isfile(candidate):
                src = candidate
                break
        else:
            raise FileNotFoundError(
                f"GLB file not found: {glb_path} "
                f"(checked absolute path, input/, output/)"
            )

    output_dir = folder_paths.get_output_directory()
    # Check if already inside output/.
    try:
        rel = os.path.relpath(src, output_dir)
        if not rel.startswith(".."):
            # Already in output — return relative position.
            parent = os.path.dirname(rel)
            subfolder = parent if parent and parent != "." else ""
            return os.path.basename(src), subfolder, "output"
    except ValueError:
        pass  # different drive on Windows — fall through to symlink

    # Need to bring it into output/. Try symlink first (instant, zero space).
    filename = os.path.basename(src)
    # Add a prefix to avoid collisions with generated files.
    dest_name = f"preview_{filename}"
    dest = os.path.join(output_dir, dest_name)
    if os.path.exists(dest) or os.path.islink(dest):
        # Already linked from a previous preview — reuse.
        if os.path.islink(dest) and os.readlink(dest) == src:
            return dest_name, "", "output"
        os.remove(dest)
    try:
        os.symlink(src, dest)
        log.info("GLBPreview: symlinked %s → %s", src, dest)
    except OSError:
        # Cross-device or no symlink permission — copy if small enough.
        size = os.path.getsize(src)
        if size > _MAX_COPY_BYTES:
            raise RuntimeError(
                f"GLB file is {size / 1024 / 1024:.0f} MB and lives outside "
                f"ComfyUI's output directory. Symlink failed (likely "
                f"cross-device). Either move the file into output/ manually "
                f"or reduce its size. Path: {src}"
            )
        shutil.copy2(src, dest)
        log.info("GLBPreview: copied %s → %s (%d MB)", src, dest, size / 1024 / 1024)

    return dest_name, "", "output"


# ════════════════════════════════════════════════════════════════════════
# Node 1: GLBPreview — 3D preview at any graph point
# ════════════════════════════════════════════════════════════════════════
class GLBPreview:
    """Preview a GLB file in ComfyUI's 3D viewer at any point in the graph.

    Accepts a STRING glb_path (the output type of Trellis, AniGen,
    composite_character, etc.) and emits the ``three_model`` UI data that
    ComfyUI-3D-Pack's viewer renders. The path passes through unchanged
    so downstream nodes still receive it.

    If the GLB lives outside ComfyUI's output/ directory, it's symlinked
    into output/ so the /view endpoint can serve it to the browser.

    Use cases:
      - Preview an intermediate Trellis mesh before auto-rigging.
      - Preview a composite character before motion baking.
      - Inspect any GLB file from disk in the canvas.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "glb_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "forceInput": True,
                        "tooltip": (
                            "Path to a GLB/GLTF/OBJ/FBX file. Can be "
                            "absolute or relative to ComfyUI's input/ "
                            "and output/ directories."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("glb_path",)
    FUNCTION = "preview"
    CATEGORY = "TechNoir/Utility"
    OUTPUT_NODE = True

    def preview(self, glb_path: str):
        filename, subfolder, file_type = _ensure_in_output(glb_path)
        return {
            "result": (glb_path,),
            "ui": {
                "three_model": [{
                    "filename": filename,
                    "subfolder": subfolder,
                    "type": file_type,
                }],
            },
        }

    @classmethod
    def IS_CHANGED(cls, glb_path: str):
        # Re-preview whenever the file's mtime changes.
        try:
            return os.path.getmtime(glb_path) if glb_path else 0
        except OSError:
            return 0


# ════════════════════════════════════════════════════════════════════════
# Node 2: GLBLoader — typed GLB file dropdown
# ════════════════════════════════════════════════════════════════════════
class GLBLoader:
    """Load a GLB file from ComfyUI's input/ directory via dropdown.

    Instead of typing a raw path STRING, the user picks from a list of
    GLB-compatible files in input/. Returns the STRING path so it drops
    into any glb_path input slot without graph changes.

    The file list is populated at workflow-parse time via INPUT_TYPES,
    so the dropdown refreshes when the user clicks "refresh" on the node
    or reloads the page.
    """

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        input_dir = folder_paths.get_input_directory()
        files = _list_glb_files(input_dir)
        if not files:
            files = ["(no GLB files in input/)"]
        return {
            "required": {
                "glb_file": (
                    files,
                    {
                        "default": files[0],
                        "tooltip": (
                            "GLB file in ComfyUI's input/ directory. "
                            "Upload GLBs via the standard ComfyUI "
                            "image upload mechanism."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("glb_path",)
    FUNCTION = "load"
    CATEGORY = "TechNoir/Utility"
    OUTPUT_NODE = False

    def load(self, glb_file: str):
        import folder_paths
        if glb_file.startswith("("):
            raise ValueError(
                f"No GLB file selected ({glb_file}). "
                f"Upload a GLB to ComfyUI's input/ directory first."
            )
        input_dir = folder_paths.get_input_directory()
        path = os.path.join(input_dir, glb_file)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"GLB file not found: {glb_file} "
                f"(expected at {path}). The file may have been moved or "
                f"deleted. Refresh the node to update the dropdown."
            )
        log.info("GLBLoader: loaded %s", path)
        return (path,)

    @classmethod
    def IS_CHANGED(cls, glb_file: str):
        import folder_paths
        input_dir = folder_paths.get_input_directory()
        path = os.path.join(input_dir, glb_file)
        try:
            return os.path.getmtime(path)
        except OSError:
            return 0


# ════════════════════════════════════════════════════════════════════════
# Node 3: TypedModelDir — typed model directory dropdown
# ════════════════════════════════════════════════════════════════════════
class TypedModelDir:
    """Select a model subdirectory from a configured root via dropdown.

    Replaces raw STRING inputs where users had to hand-type absolute
    checkpoint roots. Instead, the user picks from a dropdown of
    subdirectories under the configured model root.

    VENDOR RE-CURE (2026-11-01) — COMFYUI EXTENSION NEVER USE ENV
    VARIABLES. The root resolves from ComfyUI's folder machinery or
    the wired graph input, never process env. For ``custom`` the
    ``custom_root`` input is the root. For a named key the
    folder_paths category of the same name carries the root (the
    endpoint statement's extra_model_folders key); when the category
    is unseated, the wired ``custom_root`` input is the fallback —
    a missing root refuses loud naming the category + the input.

    Returns the full path as a STRING so it drops into any existing
    path input slot.
    """

    @classmethod
    def INPUT_TYPES(cls):
        # The root key selects the folder_paths category carrying it.
        # E.g. key="anigen" → the "anigen" extra_model_folders key.
        return {
            "required": {
                "root_key": (
                    ["anigen", "trellis", "somax", "custom"],
                    {
                        "default": "custom",
                        "tooltip": (
                            "Which model root to browse. Selects the "
                            "folder_paths category of the same name. "
                            "Use 'custom' to type an explicit root path."
                        ),
                    },
                ),
                "custom_root": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "forceInput": True,
                        "tooltip": (
                            "Explicit root path (used when root_key="
                            "'custom' or when the folder category is "
                            "not seated)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("directory",)
    FUNCTION = "select"
    CATEGORY = "TechNoir/Utility"
    OUTPUT_NODE = False

    # Cache the last-seen subdirectory list so VALIDATE_INPUTS can check
    # without calling INPUT_TYPES again (which would re-scan the disk).
    _last_dirs: dict[str, list[str]] = {}

    def select(self, root_key: str, custom_root: str):
        root = self._resolve_root(root_key, custom_root)
        if not root or not os.path.isdir(root):
            raise FileNotFoundError(
                f"Model root not found or not a directory: {root!r} "
                f"(root_key={root_key!r} — seat the {root_key} key in "
                f"the endpoint statement's extra_model_folders or wire "
                f"an explicit custom_root)."
            )
        # Return the root itself. Downstream nodes (AniGenLoader etc.)
        # take it from here. The user connects this output to ckpt_root.
        return (root,)

    @classmethod
    def _resolve_root(cls, root_key: str, custom_root: str) -> str:
        """Resolve the model root from folder_paths or custom_root."""
        if root_key == "custom":
            return custom_root.strip()
        try:
            import folder_paths
            hits = folder_paths.get_folder_paths(root_key)
        except ImportError:
            hits = []
        if hits:
            return hits[0]
        # Fall back to the wired custom_root when the category is
        # unseated (the picker then lists it, or refuses loud above).
        return custom_root.strip()

    @classmethod
    def IS_CHANGED(cls, root_key: str, custom_root: str):
        root = cls._resolve_root(root_key, custom_root)
        try:
            # Changed when the root directory's mtime changes
            # (new subdirectories added/removed).
            return os.path.getmtime(root)
        except OSError:
            return 0


# ════════════════════════════════════════════════════════════════════════
# Model-dir pickers — typed dropdowns for family-specific model roots
# ════════════════════════════════════════════════════════════════════════
# Each loader node (KimodoLoader ``model_name``, HYMotionTextTo3D
# ``model_path``, SeeThroughDecompose ``layerdiff_path``/``marigold_path``)
# exposes a raw STRING input. That forces canvas users to hand-type
# absolute checkpoint paths by hand.
#
# These pickers apply the same COMBO-dropdown pattern as GLBLoader: they
# enumerate the real model subdirectories on disk at INPUT_TYPES time and
# return a STRING, so they drop straight into the existing STRING inputs
# with zero graph changes. The headless server path (builders.py passing
# model_path/model_name explicitly) is untouched.

def _picker_root(
    folder_category: str | None = None,
    folder_sub: str = "",
) -> str:
    """Resolve a picker root: ComfyUI folder_paths category ONLY.

    VENDOR RE-CURE (2026-11-01) — no hardcoded absolute model roots,
    no deployment env. The folder_paths category (+ optional subdir)
    carries the root; otherwise "" — the picker lists nothing and
    pick() refuses loud via the existing "(no model directories
    found)" arm, naming the category seat.
    """
    if folder_category:
        try:
            import folder_paths
            hits = folder_paths.get_folder_paths(folder_category)
        except ImportError:
            hits = []
        if hits:
            return os.path.join(hits[0], folder_sub) if folder_sub else hits[0]
    return ""


def _make_model_dir_picker(
    node_name: str,
    display_name: str,
    folder_category: str | None = None,
    folder_sub: str = "",
    path_format: str = "path",
    tooltip: str = "",
):
    """Factory for a model-directory dropdown node.

    VENDOR RE-CURE (2026-11-01) — every location rides ComfyUI's
    folder machinery (never process env, never a hardcoded root).

    Args:
        node_name: ComfyUI node class name (also the mapping key).
        display_name: Human-readable name for the node menu.
        folder_category: ComfyUI folder_paths category carrying the
            root (endpoint statement's extra_model_folders key).
        folder_sub: Subdir under the category root (DECL lane_homes).
        path_format: What the node returns for the selected subdir:
            - "path"       → absolute path to the subdir
            - "name"       → bare subdir name (e.g. Kimodo model_name,
                             which the loader resolves against the
                             avatar folder category)
            - "nested"     → ``<root>/<subdir>/<subdir>`` (HY-Motion's
                             ckpt layout puts the model dir inside a
                             same-named wrapper dir).
    """
    # VENDOR RE-CURE: one resolution for every door (INPUT_TYPES, pick,
    # IS_CHANGED) — the folder_category/folder_sub root, else "" (the
    # loud not-found arm naming the category seat).
    if not tooltip:
        tooltip = (
            f"Model subdirectory under the {folder_category}"
            + (f"/{folder_sub}" if folder_sub else "")
            + " folder category (endpoint extra_model_folders)."
        )

    def _resolve() -> str:
        return _picker_root(folder_category, folder_sub)

    class _ModelDirPicker:
        @classmethod
        def INPUT_TYPES(cls):
            root = _resolve()
            dirs = _list_subdirs(root)
            if not dirs:
                dirs = ["(no model directories found)"]
            return {
                "required": {
                    "model_dir": (
                        dirs,
                        {
                            "default": dirs[0],
                            "tooltip": tooltip,
                        },
                    ),
                },
            }

        RETURN_TYPES = ("STRING",)
        RETURN_NAMES = ("model_path",)
        FUNCTION = "pick"
        CATEGORY = "TechNoir/Utility"
        OUTPUT_NODE = False

        def pick(self, model_dir: str):
            if model_dir.startswith("("):
                raise ValueError(
                    f"No model directories found — seat the "
                    f"{folder_category or '(no category)'} key in the "
                    f"endpoint statement's extra_model_folders and "
                    f"regenerate data/runtime/comfyui/"
                    f"extra_model_paths.yaml (node "
                    f"--experimental-strip-types "
                    f"packages/engines/comfyui-cordis/scripts/"
                    f"provision.ts paths)."
                )
            root = _resolve()
            if path_format == "name":
                return (model_dir,)
            if path_format == "nested":
                return (os.path.join(root, model_dir, model_dir),)
            return (os.path.join(root, model_dir),)

        @classmethod
        def IS_CHANGED(cls, model_dir: str):
            root = _resolve()
            try:
                return os.path.getmtime(root)
            except OSError:
                return 0

    _ModelDirPicker.__name__ = node_name
    _ModelDirPicker.__qualname__ = node_name
    _ModelDirPicker.__doc__ = (
        f"Pick a {display_name} model directory from a dropdown. "
        f"Returns a STRING path compatible with the loader's raw input."
    )
    return _ModelDirPicker


# KimodoLoader.model_name — the loader resolves the bare name against
# the avatar folder category, so we return the bare subdir name.
# VENDOR RE-CURE: the root rides ComfyUI's avatar folder key (DECL
# lane_homes avatar/kimodo) — no literal, no env, no silent fallback.
KimodoModelDir = _make_model_dir_picker(
    node_name="KimodoModelDir",
    display_name="Kimodo",
    folder_category="avatar",
    folder_sub="kimodo",
    path_format="name",
    tooltip=(
        "Kimodo checkpoint (model_name). The name is resolved against "
        "ComfyUI's avatar folder key (DECL lane_homes avatar/kimodo)."
    ),
)

# HYMotionTextTo3D.model_path — the ckpt lives at
# <root>/<variant>/<variant> (wrapper dir + same-named model dir).
# VENDOR RE-CURE: the root rides ComfyUI's hymotion folder key — the
# picker lists nothing and pick() refuses loud until the key is seated.
HYMotionModelDir = _make_model_dir_picker(
    node_name="HYMotionModelDir",
    display_name="HY-Motion",
    folder_category="hymotion",
    path_format="nested",
    tooltip=(
        "HY-Motion checkpoint variant. Resolves to the nested model path "
        "<root>/<variant>/<variant> expected by HYMotionTextTo3D; the "
        "root rides ComfyUI's hymotion folder key."
    ),
)

# SeeThroughDecompose.layerdiff_path / marigold_path — pick the model
# root once, wire the output to either input as needed. VENDOR RE-CURE:
# the root rides ComfyUI's seethrough folder key.
SeeThroughModelDir = _make_model_dir_picker(
    node_name="SeeThroughModelDir",
    display_name="See-Through",
    folder_category="seethrough",
    path_format="path",
    tooltip=(
        "See-Through model subdirectory (layerdiff3d, marigold, …) under "
        "ComfyUI's seethrough folder key. Wire this into "
        "SeeThroughDecompose's layerdiff_path or marigold_path."
    ),
)

# AniGenLoader.ckpt_root — the root itself is the checkpoint directory;
# TypedModelDir already covers this, so no separate picker node is needed
# here.


# ════════════════════════════════════════════════════════════════════════
# Node 4: MotionPreview — animated stick-figure preview for motion NPZ
# ════════════════════════════════════════════════════════════════════════

# SOMA-77 skeleton connectivity — pairs of joint indices forming bones.
# Joint indices follow the SOMA / Kimodo convention (22 joints).
# Reference: media/poser/soma_schema.py
_SOMA_BONES = [
    (0, 1),    # root → pelvis
    (1, 2),    # pelvis → spine
    (2, 3),    # spine → neck
    (3, 4),    # neck → head
    (2, 5),    # spine → left_shoulder
    (5, 6),    # left_shoulder → left_elbow
    (6, 7),    # left_elbow → left_wrist
    (2, 8),    # spine → right_shoulder
    (8, 9),    # right_shoulder → right_elbow
    (9, 10),   # right_elbow → right_wrist
    (1, 11),   # pelvis → left_hip
    (11, 12),  # left_hip → left_knee
    (12, 13),  # left_knee → left_ankle
    (1, 14),   # pelvis → right_hip
    (14, 15),  # right_hip → right_knee
    (15, 16),  # right_knee → right_ankle
]

_JOINT_NAMES = [
    "root", "pelvis", "spine", "neck", "head",
    "l_shoulder", "l_elbow", "l_wrist",
    "r_shoulder", "r_elbow", "r_wrist",
    "l_hip", "l_knee", "l_ankle",
    "r_hip", "r_knee", "r_ankle",
]


class MotionPreview:
    """Preview a SOMA-77 motion NPZ as animated stick-figure keyframes.

    Reads the joint 3D positions from the NPZ, renders N evenly-spaced
    keyframe poses as a single image grid, and returns it as a preview.
    This gives a quick visual summary of the motion without needing
    Blender or a full 3D viewport.

    The NPZ format follows the SOMA / Kimodo convention:
      - ``positions``: (T, J, 3) array of joint positions over T frames
        with J joints per frame.
      - ``quaternions``: (T, J, 4) array — optional, not used for preview.

    Use cases:
      - Inspect a KimodoTextToPose result before applying it to a rig.
      - Verify motion transfer quality before baking.
      - Debug motion interpolation artifacts.

    For a full 3D animated preview, use GLBPreview on the baked output.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "forceInput": True,
                        "tooltip": (
                            "Path to a SOMA-77 motion NPZ file "
                            "(output of KimodoTextToPose or HYMotion)."
                        ),
                    },
                ),
                "num_keyframes": (
                    "INT",
                    {
                        "default": 6,
                        "min": 3,
                        "max": 12,
                        "tooltip": (
                            "Number of keyframe poses to render in the "
                            "grid. More frames = denser preview but "
                            "larger image."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("motion_path",)
    FUNCTION = "preview"
    CATEGORY = "TechNoir/Utility"
    OUTPUT_NODE = True

    def preview(self, motion_path: str, num_keyframes: int):
        if not motion_path or not motion_path.strip():
            raise ValueError("MotionPreview: motion_path is empty")

        path = motion_path.strip()
        # Resolve relative paths.
        if not os.path.isabs(path) or not os.path.isfile(path):
            import folder_paths
            for d in (folder_paths.get_input_directory(), folder_paths.get_output_directory()):
                candidate = os.path.join(d, path)
                if os.path.isfile(candidate):
                    path = candidate
                    break

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"MotionPreview: NPZ not found: {motion_path}"
            )

        # Load the NPZ and render keyframes.
        import numpy as np

        data = np.load(path, allow_pickle=True)
        # Try common key names for joint positions.
        positions = None
        for key in ("positions", "joints", "joint_positions", "motion"):
            if key in data:
                arr = data[key]
                if arr.ndim == 3 and arr.shape[-1] == 3:
                    positions = arr
                    break
        if positions is None:
            # As a fallback, try the first array that looks like positions.
            for key in data.files:
                arr = data[key]
                if arr.ndim == 3 and arr.shape[-1] == 3:
                    positions = arr
                    break

        if positions is None:
            raise RuntimeError(
                f"MotionPreview: could not find joint positions in NPZ. "
                f"Expected (T, J, 3) array. Keys present: {list(data.files)}. "
                f"NPZ may not be a SOMA-77 motion file."
            )

        total_frames = positions.shape[0]
        n_joints = positions.shape[1]
        log.info(
            "MotionPreview: %s — %d frames, %d joints",
            os.path.basename(path), total_frames, n_joints,
        )

        # Select keyframe indices evenly across the motion.
        num_keyframes = max(3, min(num_keyframes, 12, total_frames))
        indices = np.linspace(0, total_frames - 1, num_keyframes, dtype=int)

        # Render the keyframe grid.
        preview_filename = self._render_keyframes(
            positions, indices, os.path.basename(path)
        )

        return {
            "result": (motion_path,),
            "ui": {
                "images": [{
                    "filename": preview_filename,
                    "subfolder": "",
                    "type": "output",
                }],
            },
        }

    def _render_keyframes(
        self,
        positions: Any,
        indices: Any,
        title: str,
    ) -> str:
        """Render keyframe poses as a grid image and save to output/.

        Returns the filename of the saved image.
        """
        import folder_paths

        # Use matplotlib (Agg backend — no display needed).
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_frames = len(indices)
        cols = min(3, n_frames)
        rows = (n_frames + cols - 1) // cols

        fig, axes = plt.subplots(
            rows, cols,
            figsize=(cols * 3, rows * 4),
            squeeze=False,
        )
        fig.suptitle(
            f"Motion Preview: {title}",
            fontsize=10, color="white", y=0.98,
        )
        fig.patch.set_facecolor("#1a1a2e")

        for i, frame_idx in enumerate(indices):
            ax = axes[i // cols][i % cols]
            pose = positions[frame_idx]

            # Plot bones.
            for parent, child in _SOMA_BONES:
                if parent < len(pose) and child < len(pose):
                    ys = [pose[parent, 2], pose[child, 2]]  # XZ plane (side view)
                    zs = [pose[parent, 1], pose[child, 1]]
                    ax.plot(ys, zs, "-", color="#e94560", linewidth=2.0)

            # Plot joints.
            ax.scatter(
                pose[:, 2], pose[:, 1],  # Y=XZ_side, Z=height
                c="#0f3460", s=20, zorder=5,
            )

            ax.set_title(
                f"Frame {frame_idx}",
                fontsize=8, color="#999",
            )
            ax.set_facecolor("#16213e")
            ax.set_aspect("equal")
            ax.tick_params(colors="#666", labelsize=6)

        # Hide unused subplots.
        for i in range(n_frames, rows * cols):
            axes[i // cols][i % cols].set_visible(False)

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        # Save to ComfyUI's output directory.
        output_dir = folder_paths.get_output_directory()
        import time as _time
        filename = f"motion_preview_{int(_time.time())}.png"
        out_path = os.path.join(output_dir, filename)
        fig.savefig(out_path, dpi=100, facecolor=fig.get_facecolor())
        plt.close(fig)

        log.info("MotionPreview: rendered %d keyframes → %s", n_frames, filename)
        return filename

    @classmethod
    def IS_CHANGED(cls, motion_path: str, num_keyframes: int):
        try:
            return os.path.getmtime(motion_path) if motion_path else 0
        except OSError:
            return 0


# ════════════════════════════════════════════════════════════════════════
# The film tail's two nodes (2026-09-22, the §20 in-graph amendment:
# the operator's provenance law — every artifact traces to a
# composition of cards; the film is assembled IN-GRAPH, never by
# harness ffmpeg)
#
# The §20 evidence was a 43h engine's OOM: the retired in-graph tail
# consumed every window's tensors as graph data, so the scheduler
# kept the whole film's backlog alive while later windows sampled.
# The file tail inverts that: each window SAVES its own file (its
# tensors die at its SaveVideo — no consumer after), and the
# assembly decodes the FILES back in, strictly after every save
# completed.
#
#   MeliteUnload       — the boundary: ordering wire + memory policy.
#   MeliteConcatVideos — the loader: output-dir prefixes → IMAGE+AUDIO+fps.
# ════════════════════════════════════════════════════════════════════════

try:
    import glob as _glob
except ImportError:  # pragma: no cover — stdlib, always present
    _glob = None

try:
    import numpy as _np
    import torch as _torch
except ImportError:  # standalone tooling/tests never decode media
    _np = None
    _torch = None

try:
    import av as _av
except ImportError:  # standalone tooling/tests never decode media
    _av = None

import re as _re


def _release_memory(unload_models: bool, *, node: str) -> None:
    """The memory boundary's ONE eviction body (F41): soft-empty the
    CUDA allocator's cached blocks, optionally unload every resident
    model first, and log the free-VRAM before/after receipt. Both
    boundary seats share it — MeliteUnload (the film tail) and
    MeliteBoundary (the pass seam's in-graph boundary) — so the
    memory policy keeps one home and one log shape.
    """
    import comfy.model_management as mm
    import torch

    def _free_gb() -> float | None:
        try:
            if not torch.cuda.is_available():
                return None
            free, _total = torch.cuda.mem_get_info()
            return free / 1e9
        except Exception:
            return None

    before = _free_gb()
    if unload_models:
        mm.unload_all_models()
    mm.soft_empty_cache()
    after_gb = _free_gb()
    if before is None or after_gb is None:
        log.info("%s: boundary passed (no CUDA seat)", node)
    else:
        log.info("%s: boundary passed (free VRAM %.2f → "
                 "%.2f GB, unload_models=%s)",
                 node, before, after_gb, bool(unload_models))


class MeliteUnload:
    """The film tail's memory boundary — ordering wire + memory policy.

    TWO jobs, one wire:

    1. ORDERING (the structural half): consumes a VIDEO passthrough
       (a window's SaveVideo output) and returns a token that
       downstream file-loaders wire as their ``after`` input.
       ComfyUI's dependency order then guarantees every loader runs
       only AFTER the saves completed — without this, a loader could
       glob the output directory before the save writes and silently
       stitch the PREVIOUS run's files (a wrong film that looks
       fine — the worst failure this pack guards against). Being the
       passthrough's last consumer also makes that tensor die here.

       THE CHAIN (2026-09-23, the cut-film fix): one boundary alone
       orders only ITS OWN save — cut-transition windows chain
       nothing, so every other window's save stayed an unordered
       island the loader could beat (receipts: the 576×768 stale
       stitch and the loud no-match on h3_t4_w2, both 2026-09-23).
       The optional ``after`` input wires a PRIOR boundary's token:
       the card emits one boundary per window save, chaining them,
       so the chain's final token transitively depends on EVERY
       save. The input is pure ordering — accepted, never read.

    2. MEMORY POLICY (the operator's reload law, 2026-09-22): the
       DEFAULT releases only the CUDA allocator's cached blocks
       (comfy.model_management.soft_empty_cache) — model WEIGHTS
       STAY resident, so the next film run pays no reload. Set
       unload_models=True to also call unload_all_models() for a
       full slate wipe (the kimodo/Hydra case: loaders that bypass
       ComfyUI's own VRAM management and need an empty GPU).

    The film tail's decode/encode is CPU-side (PyAV → torch CPU
    tensors), so it never competes with resident weights — the
    default costs nothing and saves minutes on the next run.

    3. THE BENCH-PASS SEAT (F41): a heavy stage (trellis ~17GB)
       starves every stage after it in one press — the bench pass
       had no unload boundary between stages, only the FILM path
       did. The ``video`` input is OPTIONAL for exactly this: wire
       any prior stage's STRING output (a saved path, a boundary
       token) into ``after``, leave ``video`` unconnected, set
       ``unload_models=True`` for a full slate wipe between heavy
       bricks. ComfyUI schedules the node behind the wired stage
       and evicts before the next stage allocates. The film law
       above is unchanged (video still accepted, still the last
       consumer when wired).
    """

    TITLE = "Melite Unload (film boundary)"
    CATEGORY = "melite/film"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("after",)
    FUNCTION = "unload"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unload_models": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "video": ("VIDEO", {
                    "tooltip": (
                        "A window's SaveVideo output — the film-tail "
                        "seat (last consumer: the tensor dies here). "
                        "OPTIONAL since F41: leave unconnected between "
                        "non-video stages and chain on `after` alone."
                    ),
                }),
                "after": ("STRING", {
                    "tooltip": (
                        "A PRIOR boundary's token — chains the boundaries "
                        "so the final token provably waits for EVERY "
                        "window save (pure ordering; never read)"
                    ),
                }),
            },
        }

    def unload(self, unload_models=False, after=None, video=None):
        # ``after`` is the chain's ordering wire only — accepted so
        # ComfyUI schedules this node behind the prior boundary; its
        # value is never read (the token is constant by design).
        # ``video`` is the film-tail seat only — accepted so the
        # tensor dies here; never read either.
        del video
        _release_memory(unload_models, node="MeliteUnload")
        return ("melite-film-boundary",)


class MeliteBoundary:
    """The pass seam's memory boundary (F41): sits ON the wire that
    hands stage A's tensor to stage B in a MERGED multi-stage plan
    (the bench pass is one prompt; ComfyUI executes only nodes
    reachable from output nodes, so an unwired boundary between
    stages is pruned, never executed — the dead-island finding).
    ``through`` returns the input untouched (wildcard ``*`` — the
    merge plane is type-blind at splice time; the engine type-
    validates at /prompt). Because the boundary sits IN the tensor
    path, the downstream stage's output-reachable subgraph pulls it
    in: the eviction runs when this node runs, which the DAG proves
    is after every node the producer depends on and before every
    consumer of the seam tensor. ``after`` accepts a prior boundary's
    token (pure ordering, never read) and ``after_out`` returns one,
    so evictions can chain in stage order later. The film tail's law
    is unchanged (MeliteUnload); both seats share _release_memory().
    """

    TITLE = "Melite Boundary (pass seam)"
    CATEGORY = "melite/film"
    RETURN_TYPES = ("*", "STRING")
    RETURN_NAMES = ("through", "after_out")
    FUNCTION = "boundary"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"unload_models": ("BOOLEAN", {"default": False})},
            "optional": {
                "through": ("*", {
                    "tooltip": (
                        "the seam's tensor — returned untouched "
                        "(the passthrough that keeps this node "
                        "output-reachable)"
                    ),
                }),
                "after": ("STRING", {
                    "tooltip": (
                        "a prior boundary's token — pure ordering, "
                        "never read"
                    ),
                }),
            },
        }

    def boundary(self, unload_models=False, through=None, after=None):
        # ``after`` is chain-ordering only (same law as MeliteUnload's
        # own ``after``): accepted so boundaries can chain in stage
        # order; its value is never read.
        _release_memory(unload_models, node="MeliteBoundary")
        return (through, after if isinstance(after, str) and after.strip()
                else "melite-film-boundary")


def _resolve_output_prefix(prefix: str) -> str:
    """One output-dir prefix → its newest ``<prefix>_<counter>_.mp4``.

    SaveVideo writes ``<prefix>_<counter:05>_.mp4`` with a process-
    monotonic counter, so newest-by-counter is THIS run's write (the
    queue serializes runs per lane; a prefix never has two live
    writers). Loud refusal when nothing matches — a missing window is
    never silently skipped.
    """
    if _glob is None:
        raise RuntimeError("melite-utility-nodes: glob unavailable")
    import folder_paths

    out_dir = folder_paths.get_output_directory()
    pattern = os.path.join(out_dir, f"{prefix}_*.mp4")
    matches = [
        p for p in _glob.glob(pattern)
        if _re.search(r"_(\d{5})_\.mp4$", p) is not None
    ]
    if not matches:
        raise RuntimeError(
            f"MeliteConcatVideos: no saved video matches prefix "
            f"{prefix!r} under the output directory ({pattern}) — the "
            f"window save must complete before this loader runs (wire "
            f"MeliteUnload's token into 'after')"
        )

    def counter_of(path: str) -> int:
        return int(_re.search(r"_(\d{5})_\.mp4$", path).group(1))

    return max(matches, key=counter_of)


def _resolve_append_path(value: str) -> str:
    """The append member's EXACT saved file (the compose face of the
    film tail, 2026-11-12 multi-window unification): an absolute
    path, or output-dir relative. Unlike a prefix member this is a
    wired runtime path (e.g. MiniMaxH3ChainAssemble's video_path
    output) — the graph's own data dependency proves the file was
    written before this node runs, so no counter glob applies. Loud
    refusal when the exact file is absent.
    """
    import folder_paths

    text = str(value or "").strip()
    if not text:
        raise RuntimeError(
            "MeliteConcatVideos: 'append' is empty — wire the exact "
            "saved-file path (e.g. ChainAssemble's video_path) or omit it"
        )
    candidate = text if os.path.isabs(text) else os.path.join(
        folder_paths.get_output_directory(), text)
    if not os.path.isfile(candidate):
        raise RuntimeError(
            f"MeliteConcatVideos: append member {text!r} resolves to no "
            f"file ({candidate}) — an exact path must exist at decode "
            f"time; its producing node must be an upstream dependency"
        )
    return candidate


def _concat_members(videos: str, append: str) -> list[tuple[str, str]]:
    """The concat's member list: prefix members in listed order, then
    the exact append member LAST (film order). One home for the
    member grammar so the node body and the unit tests judge the
    same law.
    """
    members = [
        (prefix, _resolve_output_prefix(prefix))
        for prefix in (p.strip() for p in str(videos).split(","))
        if prefix
    ]
    text = str(append or "").strip()
    if text:
        members.append((text, _resolve_append_path(text)))
    return members


def _decode_video_frames(path: str):
    """One file → (frames [N,H,W,C] float 0..1 torch, fps float)."""
    if _av is None or _torch is None:
        raise RuntimeError(
            "melite-utility-nodes: PyAV (av) is required to decode video files"
        )
    with _av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        frames = []
        for frame in container.decode(streams=stream.index):
            rgb = frame.reformat(format="rgb24").to_ndarray()
            frames.append(_torch.from_numpy(rgb).float() / 255.0)
        if not frames:
            raise ValueError(f"No video frames decoded from {path}")
        return _torch.stack(frames, dim=0), fps


def _decode_audio_track(path: str, fallback_sec: float):
    """One file → AUDIO dict {waveform [1,C,N], sample_rate} — the
    engine's own convention (PyAV decode, never torchaudio: this venv
    does not ship TorchCodec — the same law as melite-audio-nodes'
    load_audio_file). Silent stereo when the file carries no audio
    track (CreateVideo needs a legal AUDIO; silence is honest)."""
    if _av is None or _torch is None:
        raise RuntimeError(
            "melite-utility-nodes: PyAV (av) is required to decode audio tracks"
        )
    with _av.open(path) as container:
        if not container.streams.audio:
            sr = 48000
            n = max(1, int(round(fallback_sec * sr)))
            return {"waveform": _torch.zeros(1, 2, n), "sample_rate": sr}
        stream = container.streams.audio[0]
        sr = int(stream.codec_context.sample_rate)
        channels = stream.channels
        frames = []
        for frame in container.decode(streams=stream.index):
            buf = _torch.from_numpy(frame.to_ndarray())
            if buf.shape[0] != channels:
                buf = buf.view(-1, channels).t()
            frames.append(buf)
        if not frames:
            raise ValueError(f"No audio frames decoded from {path}")
        wav = _torch.cat(frames, dim=1)
        if wav.dtype == _torch.int16:
            wav = wav.float() / (2 ** 15)
        elif wav.dtype == _torch.int32:
            wav = wav.float() / (2 ** 31)
        return {"waveform": wav.unsqueeze(0), "sample_rate": sr}


class MeliteConcatVideos:
    """Load saved window FILES back into the graph — IMAGE + AUDIO + fps.

    The film-assemble half of the §20 amendment: windows save to disk
    (their tensors die at their own SaveVideo), then THIS node decodes
    the files fresh and concatenates them — video frames along the
    batch axis, audio tracks along time. The film is a graph output,
    not a harness side-effect.

    ``videos``: comma list of OUTPUT-DIR PREFIXES (the SaveVideo
    filename_prefixes, e.g. ``h3-film/h3_t4_w1,h3-film/h3_t4_w2``) —
    each resolves at RUNTIME (post-save) to the newest
    ``<prefix>_<counter>_.mp4``. No validate-time existence check:
    the files are written by UPSTREAM nodes of this very prompt.

    ``after``: the MeliteUnload boundary token (REQUIRED) — the
    ordering wire proving every save completed before any decode
    starts. Absent it, this node refuses loudly rather than risk
    stitching a previous run's stale files.

    ``append`` (optional, the compose face — 2026-11-12 multi-window
    unification): an EXACT saved-file path appended as the LAST
    member after the prefix list. This is how an in-chain assembly
    (MiniMaxH3ChainAssemble's video_path output, wired) joins a
    by-file head: the wired string is a runtime path whose producing
    node is an upstream dependency of this very input, so the graph
    itself proves the write completed — no boundary token and no
    counter glob apply. Absolute, or output-dir relative; loud
    refusal when the exact file is absent. At least one prefix
    member still rides ``videos`` (a pure append is a different
    concern).

    Loud refusals (never a silently-wrong film): a prefix with no
    match, a missing append file, mismatched fps, or mismatched
    sample rates across windows.
    """

    TITLE = "Melite Concat Videos (file tail)"
    CATEGORY = "melite/film"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "concat"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "videos": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Comma list of output-dir SaveVideo prefixes, in film order",
                }),
                "after": ("STRING", {
                    "tooltip": "The MeliteUnload boundary token — proof every save completed",
                }),
            },
            "optional": {
                "append": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Optional EXACT saved-file path appended as the last member "
                               "(e.g. ChainAssemble's wired video_path) — the in-chain "
                               "assembly compose face",
                }),
            },
        }

    def concat(self, videos, after, append=""):
        if _np is None or _torch is None:
            raise RuntimeError(
                "melite-utility-nodes: numpy + torch are required to decode media"
            )
        prefixes = [p.strip() for p in str(videos).split(",") if p.strip()]
        if len(prefixes) == 0:
            raise RuntimeError(
                "MeliteConcatVideos: 'videos' is empty — the film tail needs "
                "at least one saved window prefix"
            )
        if not str(after).strip():
            raise RuntimeError(
                "MeliteConcatVideos: 'after' is empty — wire MeliteUnload's "
                "token (the ordering proof that every save completed)"
            )
        members = _concat_members(videos, str(append or ""))
        image_batches = []
        audio_wavs = []
        sample_rate = None
        fps = None
        for label, path in members:
            frames, this_fps = _decode_video_frames(path)
            if fps is None:
                fps = this_fps
            elif abs(this_fps - fps) > 0.01:
                raise RuntimeError(
                    f"MeliteConcatVideos: member {label!r} plays at "
                    f"{this_fps}fps but the film is {fps}fps — every member "
                    f"must share the clock (never a silently-restamped film)"
                )
            audio = _decode_audio_track(path, frames.shape[0] / this_fps)
            if sample_rate is None:
                sample_rate = audio["sample_rate"]
            elif audio["sample_rate"] != sample_rate:
                raise RuntimeError(
                    f"MeliteConcatVideos: member {label!r} samples at "
                    f"{audio['sample_rate']}Hz but the film runs "
                    f"{sample_rate}Hz — every member must share the rate"
                )
            image_batches.append(frames)
            audio_wavs.append(audio["waveform"])
        # channel broadcast to the widest window (mono → stereo
        # repeats; never a dropped channel)
        max_ch = max(w.shape[1] for w in audio_wavs)
        aligned = []
        for w in audio_wavs:
            if w.shape[1] < max_ch:
                w = w.repeat_interleave(max_ch // w.shape[1], dim=1)
            aligned.append(w)
        images = _torch.cat(image_batches, dim=0)
        waveform = _torch.cat(aligned, dim=2)
        return (images, {"waveform": waveform, "sample_rate": sample_rate}, fps)


class MeliteOverlapJoinVideos:
    """Load saved window FILES and BLEND the carried overlap at every join.

    The F61 splice seat (the 2026-11-14 refine-seam audit): a refine
    bag's consecutive windows re-render the same source span — window
    k's tail and window k+1's head are TWO independent denoise
    realisations of those frames. ``MeliteConcatVideos`` after a
    head-trim resolves the duplication with a HARD CUT (the audit's
    r89→r90 pop: adjacent-frame SSIM 0.495 against the film's 0.605
    floor); THIS node resolves it with a linear crossfade over the
    overlap — the skill doc's hand-ffmpeg ``xfade`` recipe made a
    compose seat (one graph output, no harness media, no host
    binaries). The blend is a SOFT STEP, never a claim of seamlessness
    (two renders stay two renders; the honest seamless road is the
    single window or the future latent carry — the skill doc's own
    verdict "POPS DO NOT WORK" is about DELIVERY, and this seat is the
    labelled best join the file plane can mount).

    ``videos``: the concat's own grammar — comma list of output-dir
    SaveVideo prefixes in film order (+ optional exact ``append`` as
    the last member).

    ``overlaps``: comma list of whole frame counts, ONE PER JOIN
    (n−1 entries for n members; a single member has no join and this
    node is the wrong seat — the concat owns it). Each entry is the
    overlap BOTH neighbours carry: member k's last ``o`` frames blend
    into member k+1's first ``o`` frames with the linear ramp
    ``w[i] = i/(o−1)`` (exactly 0 → exactly 1: the blend begins as
    the left render and ends as the right render, so neither span
    boundary steps), so the join CONSUMES the duplication:

        assembled = Σ frames(member k) − Σ overlaps(k)

    Audio crossfades over the SAME span (samples = round(o / fps ×
    sample_rate), clamped to both members' own head/tail) with the
    same ramp — the soundtrack never hard-cuts where the picture
    blends. Channel broadcast to the widest member before the blend
    (mono → stereo repeats; never a dropped channel).

    ``after``: the MeliteUnload boundary token (REQUIRED, the concat's
    own law — proof every save completed before any decode).

    Loud refusals (never a silently-wrong film): a malformed overlap
    list (count or values), an overlap with no un-blended frame left
    on either side, and the concat's own fps / sample-rate mismatch
    voices.
    """

    TITLE = "Melite Overlap Join Videos (file tail)"
    CATEGORY = "melite/film"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "join"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "videos": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Comma list of output-dir SaveVideo prefixes, in film order",
                }),
                "overlaps": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Comma list of overlap frame counts — one per join (n−1 for n members)",
                }),
                "after": ("STRING", {
                    "tooltip": "The MeliteUnload boundary token — proof every save completed",
                }),
            },
            "optional": {
                "append": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Optional EXACT saved-file path appended as the last member",
                }),
            },
        }

    def join(self, videos, overlaps, after, append=""):
        if not str(videos).strip():
            raise RuntimeError(
                "MeliteOverlapJoinVideos: 'videos' is empty — the film tail "
                "needs at least one saved window prefix"
            )
        if not str(after).strip():
            raise RuntimeError(
                "MeliteOverlapJoinVideos: 'after' is empty — wire MeliteUnload's "
                "token (the ordering proof that every save completed)"
            )
        members = _concat_members(videos, str(append or ""))
        joins = _overlap_counts(str(overlaps), len(members))
        image_batches = []
        audio_wavs = []
        sample_rate = None
        fps = None
        for label, path in members:
            frames, this_fps = _decode_video_frames(path)
            if fps is None:
                fps = this_fps
            elif abs(this_fps - fps) > 0.01:
                raise RuntimeError(
                    f"MeliteOverlapJoinVideos: member {label!r} plays at "
                    f"{this_fps}fps but the film is {fps}fps — every member "
                    f"must share the clock (never a silently-restamped film)"
                )
            audio = _decode_audio_track(path, frames.shape[0] / this_fps)
            if sample_rate is None:
                sample_rate = audio["sample_rate"]
            elif audio["sample_rate"] != sample_rate:
                raise RuntimeError(
                    f"MeliteOverlapJoinVideos: member {label!r} samples at "
                    f"{audio['sample_rate']}Hz but the film runs "
                    f"{sample_rate}Hz — every member must share the rate"
                )
            image_batches.append(frames)
            audio_wavs.append(audio["waveform"])
        # channel broadcast to the widest member (the concat's own law,
        # BEFORE any blend so the ramp mixes like-for-like channels)
        max_ch = max(w.shape[1] for w in audio_wavs)
        aligned = []
        for w in audio_wavs:
            if w.shape[1] < max_ch:
                w = w.repeat_interleave(max_ch // w.shape[1], dim=1)
            aligned.append(w)
        # the blend walk: fold member k+1 into the running film over
        # the stated overlap — the ramp is the ONE weight law, shared
        # by frames and samples (raised midpoints, never an endpoint)
        images = image_batches[0]
        waveform = aligned[0]
        for k, overlap in enumerate(joins):
            nxt_images = image_batches[k + 1]
            nxt_wave = aligned[k + 1]
            if overlap >= images.shape[0] or overlap >= nxt_images.shape[0]:
                raise RuntimeError(
                    f"MeliteOverlapJoinVideos: join {k} overlap {overlap} f "
                    f"against {images.shape[0]} f + {nxt_images.shape[0]} f "
                    f"members — an overlap must leave an un-blended frame on "
                    f"both sides (the join consumes the duplication, never "
                    f"the whole member)"
                )
            ramp = _overlap_ramp(overlap, images.dtype).view(overlap, 1, 1, 1)
            head = nxt_images[:overlap]
            blended = images[-overlap:] * (1.0 - ramp) + head * ramp
            images = _torch.cat((images[:-overlap], blended, nxt_images[overlap:]), dim=0)
            span = min(
                int(round(overlap / fps * sample_rate)),
                waveform.shape[2],
                nxt_wave.shape[2],
            )
            if span > 0:
                a_ramp = _overlap_ramp(span, waveform.dtype).view(1, 1, span)
                a_blend = (
                    waveform[..., -span:] * (1.0 - a_ramp)
                    + nxt_wave[..., :span] * a_ramp
                )
                waveform = _torch.cat(
                    (waveform[..., :-span], a_blend, nxt_wave[..., span:]), dim=2
                )
            else:
                waveform = _torch.cat((waveform, nxt_wave), dim=2)
        return (images, {"waveform": waveform, "sample_rate": sample_rate}, fps)


def _overlap_ramp(count: int, dtype) -> "_torch.Tensor":
    """The blend's ONE weight law (frames and samples share it): a
    linear ramp from EXACTLY 0 to EXACTLY 1 — the blend begins as
    the left render and ENDS as the right render, so neither boundary
    of the blended span steps (C1 continuity at both ends, the
    smoothest join the file plane can mount). A single-frame blend
    is the even mix (there is no walk to make).
    """
    if count < 2:
        return _torch.full((count,), 0.5, dtype=dtype)
    return _torch.arange(count, dtype=dtype).div_(count - 1)


def _overlap_counts(overlaps: str, member_count: int) -> list[int]:
    """The join grammar's one home (the node body and the unit tests
    judge the same law): n−1 whole frame counts for n members, each
    at least one frame (a zero overlap is a plain concat — the other
    node's seat, refused here so the compose never mounts a blend
    that blends nothing).
    """
    if member_count < 2:
        raise RuntimeError(
            "MeliteOverlapJoinVideos: one member has no join — the overlap "
            "join is for n≥2 films (the plain concat owns single members)"
        )
    parts = [p.strip() for p in str(overlaps).split(",") if p.strip()]
    if len(parts) != member_count - 1:
        raise RuntimeError(
            f"MeliteOverlapJoinVideos: {len(parts)} overlap entries against "
            f"{member_count} members — one overlap per join (n−1), stated "
            f"in film order"
        )
    counts = []
    for p in parts:
        try:
            value = int(p)
        except ValueError:
            raise RuntimeError(
                f"MeliteOverlapJoinVideos: overlap {p!r} is not a whole "
                f"frame count"
            ) from None
        if value < 1:
            raise RuntimeError(
                f"MeliteOverlapJoinVideos: overlap {value} f — a join blends "
                f"at least one frame (a zero overlap is the plain concat's "
                f"seat, not this node's)"
            )
        counts.append(value)
    return counts


class MeliteFrameSheet:
    """One saved video → a contact-sheet IMAGE (evenly spaced frames).

    The melite_view film arm's decode seat (roadmap §"host binaries"):
    the tool must not shell to ffmpeg, and the harness must not become
    a codec vendor — so the ENGINE decodes (PyAV, the same seat
    MeliteConcatVideos rides) and composes the sheet as a graph output
    the tool reads back through /view. Two frames per row, rows
    stacked — the sheet shape the observe arm always attached.

    ``video``: path to a saved video — absolute, or relative to the
    engine's output directory. ``stamps``: frame count (1..12).
    ``width``: per-frame width in px (aspect kept). Loud refusals
    (never a silently-wrong sheet): a missing file, an undecodable
    container, an empty frame stream.
    """

    TITLE = "Melite Frame Sheet (view arm)"
    CATEGORY = "melite/view"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("sheet",)
    FUNCTION = "sheet"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Path to a saved video (absolute, or output-dir relative)",
                }),
                "stamps": ("INT", {
                    "default": 6, "min": 1, "max": 12,
                    "tooltip": "How many evenly spaced frames tile the sheet",
                }),
                "width": ("INT", {
                    "default": 320, "min": 64, "max": 1920,
                    "tooltip": "Per-frame width in px (aspect kept)",
                }),
            },
        }

    def sheet(self, video, stamps, width):
        if _torch is None or _np is None:
            raise RuntimeError(
                "melite-utility-nodes: torch + numpy are required to build a frame sheet"
            )
        path = _resolve_media_path(str(video), "MeliteFrameSheet")
        try:
            frames, _fps = _decode_video_frames(path)
        except IndexError:
            # PyAV's own voice for an audio-only container is a bare
            # 'tuple index out of range' — a view arm names itself
            raise RuntimeError(
                f"MeliteFrameSheet: no video stream in {path} — the "
                "sheet arm decodes films only"
            ) from None
        k = max(1, min(int(stamps), frames.shape[0]))
        picks = [round(i * (frames.shape[0] - 1) / (k - 1)) for i in range(k)] if k > 1 else [0]
        picked = frames[picks]  # [k,H,W,C]
        # per-frame width normalize (aspect kept) — the scale=320:-1 law
        resized = []
        for f in picked:
            new_h = max(1, round(f.shape[0] * (int(width) / f.shape[1])))
            r = _torch.nn.functional.interpolate(
                f.permute(2, 0, 1).unsqueeze(0), size=(new_h, int(width)),
                mode="bilinear", align_corners=False,
            )[0].permute(1, 2, 0)
            resized.append(r)
        # pad every frame to the tallest so rows align, two per row
        tall = max(r.shape[0] for r in resized)
        padded = [
            _torch.nn.functional.pad(r, (0, 0, 0, tall - r.shape[0]))
            for r in resized
        ]
        rows = [
            _torch.cat(padded[i:i + 2], dim=1)
            for i in range(0, len(padded), 2)
        ]
        # a lone odd tail frame pads to the row's own width (a sheet
        # row is never half-empty black)
        last = rows[-1]
        if last.shape[1] != rows[0].shape[1]:
            rows[-1] = _torch.nn.functional.pad(
                last, (0, rows[0].shape[1] - last.shape[1])
            )
        sheet = _torch.cat(rows, dim=0).unsqueeze(0)
        return (sheet,)


class MeliteWaveform:
    """One saved audio file → a waveform IMAGE (min/max envelope).

    The melite_view audio arm's decode seat: PyAV decodes the file
    (never a harness-side ffmpeg), the envelope renders as filled
    columns — the showwavespic shape the observe arm always attached.

    ``audio``: path to a saved audio file — absolute, or relative to
    the engine's output directory. Loud refusals: a missing file, an
    undecodable container, an empty sample stream.
    """

    TITLE = "Melite Waveform (view arm)"
    CATEGORY = "melite/view"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("waveform",)
    FUNCTION = "waveform"

    # showwavespic's own palette (the observe arm's sheet was always
    # #9db4ff on black — the shape is pinned, not redrawn)
    _RGB = (0x9D / 255.0, 0xB4 / 255.0, 0xFF / 255.0)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Path to a saved audio file (absolute, or output-dir relative)",
                }),
                "width": ("INT", {
                    "default": 640, "min": 64, "max": 3840,
                    "tooltip": "Sheet width in px",
                }),
                "height": ("INT", {
                    "default": 240, "min": 64, "max": 2160,
                    "tooltip": "Sheet height in px",
                }),
            },
        }

    def waveform(self, audio, width, height):
        if _av is None or _torch is None:
            raise RuntimeError(
                "melite-utility-nodes: PyAV (av) + torch are required to render a waveform"
            )
        path = _resolve_media_path(str(audio), "MeliteWaveform")
        with _av.open(path) as container:
            if not container.streams.audio:
                raise ValueError(f"No audio stream in {path}")
            stream = container.streams.audio[0]
            chunks = []
            for frame in container.decode(streams=stream.index):
                buf = _torch.from_numpy(frame.to_ndarray()).float()
                if buf.dim() > 1:
                    buf = buf.mean(dim=0)
                chunks.append(buf)
            if not chunks:
                raise ValueError(f"No audio frames decoded from {path}")
            mono = _torch.cat(chunks, dim=0)
        w, h = int(width), int(height)
        # min/max envelope per column (the showwavespic law: both
        # halves of every column)
        seg_len = max(1, int(mono.shape[0] // w))
        canvas = _torch.zeros(3, h, w)
        for c in range(w):
            s = mono[c * seg_len:(c + 1) * seg_len]
            if s.numel() == 0:
                continue
            top = round((1.0 - min(1.0, float(s.max()))) * (h - 1) / 2)
            bot = round((1.0 + max(-1.0, float(s.min()))) * (h - 1) / 2)
            if bot <= top:
                bot = min(h - 1, top + 1)
            for ch, v in enumerate(self._RGB):
                canvas[ch, top:bot + 1, c] = v
        return (canvas.permute(1, 2, 0).unsqueeze(0),)


def _resolve_media_path(raw: str, who: str) -> str:
    """A media path for the view nodes: absolute as-is, else resolved
    against the engine's output directory (where the estate's runs
    land). Loud refusal when the file is absent — a view arm never
    renders a blank sheet for a missing film."""
    p = str(raw).strip()
    if not p:
        raise RuntimeError(f"{who}: the media path is empty")
    if not os.path.isabs(p):
        import folder_paths

        p = os.path.join(folder_paths.get_output_directory(), p)
    if not os.path.isfile(p):
        raise RuntimeError(f"{who}: no media file at {p!r}")
    return p


# ════════════════════════════════════════════════════════════════════════
# H3 chain store listings — the estate's deferred-upscale discovery seat.
# The upstream MiniMaxH3-Context-Loop pack checkpoints each chain scene at
# ``<output>/h3_chains/<run>/checkpoints/clip_%04d.<rev32>.json`` and its
# CheckpointManager node wants a ``selection_json`` the browser UI authors.
# The estate's whole-film 2x upscale pass needs that selection headlessly:
# name a run, read each scene's saved revisions, default to the newest.
# Pure layout reads over the pack's documented store — never an import of
# its internals, never a mutation.
# ════════════════════════════════════════════════════════════════════════

_H3_CHAINS_DIRNAME = "h3_chains"
_H3_LAYOUT_RELPATH = os.path.join(".h3", "layout.json")
_H3_LAYOUT_FORMAT = "h3_directory_layout"
_H3_LAYOUT_VERSION = 1
_CHECKPOINT_RE = _re.compile(r"^clip_(\d{4})\.([0-9a-f]{32})\.json$")
_RUN_NAME_RE = _re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _h3_layout_organized(project: str) -> bool | None:
    """The pack family's own layout-marker read (chain_layout.py's
    `_layout` predicate: format h3_directory_layout, version 1). The
    listing pack must never import the writer's internals — a
    dependency on the upstream pack would couple a reader to its
    change surface — so the marker is read directly here: True when
    organized (state lives under .h3/), False when absent (the
    legacy tree), None when a marker exists but fails the format
    check.
    @param project: the run's project directory
    @returns True/False/None per the marker above"""
    import json

    marker = os.path.join(project, _H3_LAYOUT_RELPATH)
    try:
        with open(marker, encoding="utf-8") as handle:
            value = json.load(handle)
    except (FileNotFoundError, NotADirectoryError):
        return False
    if (isinstance(value, dict)
            and value.get("format") == _H3_LAYOUT_FORMAT
            and value.get("version") == _H3_LAYOUT_VERSION):
        return True
    return None


def _h3_state_root(project: str) -> str:
    """The state root for a run project (chain_layout.py's
    state_root, the pack family's own law): the .h3/ directory when
    the layout is organized, the project itself when legacy.
    @param project: the run's project directory
    @returns the directory holding the checkpoints/ directory"""
    if _h3_layout_organized(project):
        return os.path.join(project, ".h3")
    return project


def _h3_chains_root() -> str:
    import folder_paths

    return os.path.join(folder_paths.get_output_directory(),
                        _H3_CHAINS_DIRNAME)


def _h3_chain_run_names() -> list[str]:
    root = _h3_chains_root()
    try:
        entries = sorted(os.listdir(root))
    except FileNotFoundError:
        return []
    return [n for n in entries
            if _RUN_NAME_RE.match(n) and os.path.isdir(os.path.join(root, n))]


def _h3_chain_scene_revisions(run_name: str) -> dict[int, list[str]]:
    """Scene → saved revision ids, ordered by checkpoint mtime.

    The checkpoints directory rides the run's own state root: the
    pack family's layouts dual (chain_layout.py's state_root law) —
    organized runs (the layout marker present, every real chain the
    Context-Loop pack writes) checkpoint under
    ``<run>/.h3/checkpoints/``; a run with no marker reads the
    legacy ``<run>/checkpoints/`` tree."""
    project = os.path.join(_h3_chains_root(), run_name)
    checkpoints = os.path.join(_h3_state_root(project), "checkpoints")
    try:
        names = sorted(os.listdir(checkpoints))
    except FileNotFoundError:
        return {}
    staged: dict[int, list[tuple[float, str]]] = {}
    for name in names:
        m = _CHECKPOINT_RE.match(name)
        if m is None:
            continue
        try:
            mtime = os.path.getmtime(os.path.join(checkpoints, name))
        except OSError:
            mtime = 0.0
        staged.setdefault(int(m.group(1)), []).append((mtime, m.group(2)))
    return {scene: [rev for _, rev in sorted(rows)]
            for scene, rows in staged.items()}


def _h3_chain_runs_command(request):
    runs = []
    root = _h3_chains_root()
    for name in _h3_chain_run_names():
        scenes = _h3_chain_scene_revisions(name)
        if not scenes:
            continue
        runs.append({
            "run_name": name,
            "scenes": len(scenes),
            "updated": os.path.getmtime(
                os.path.join(_h3_state_root(os.path.join(root, name)),
                             "checkpoints")),
        })
    return _json_response({"runs": runs})


def _h3_checkpoint_readable(project: str, scene: int, revision: str) -> bool:
    """Whether the scene's checkpoint sidecar parses as JSON — the F35
    listing flag: the revision grammar proves a FILE exists, never that
    it READS (the burn died on a 0-byte manifest the listing still
    offered). One small json.load per scene row, latest revision only."""
    path = os.path.join(_h3_state_root(project), "checkpoints",
                        "clip_%04d.%s.json" % (scene, revision))
    import json as _json
    try:
        with open(path, encoding="utf-8") as handle:
            _json.load(handle)
    except (OSError, ValueError):
        return False
    return True


def _h3_chain_checkpoints_command(request):
    run_name = str(request.query.get("run", "")).strip()
    if not _RUN_NAME_RE.match(run_name):
        return _json_response({
            "error": "name a chain run (?run=<run_name>)",
            "runs": _h3_chain_run_names(),
        }, status=400)
    scenes = _h3_chain_scene_revisions(run_name)
    if not scenes:
        return _json_response({
            "error": f"chain run '{run_name}' holds no scene checkpoints",
            "runs": [n for n in _h3_chain_run_names()
                     if _h3_chain_scene_revisions(n)],
        }, status=404)
    project = os.path.join(_h3_chains_root(), run_name)
    return _json_response({
        "run_name": run_name,
        "scenes": [
            {"scene": scene, "revisions": revisions,
             "latest": revisions[-1],
             "manifest_readable": _h3_checkpoint_readable(
                 project, scene, revisions[-1])}
            for scene, revisions in sorted(scenes.items())
        ],
    })


def _json_response(payload, status: int = 200):
    from aiohttp import web

    return web.json_response(payload, status=status)


try:
    from aiohttp import web as _web
except ImportError:
    _web = None
try:
    from server import PromptServer as _PromptServer
except ImportError:
    _PromptServer = None

if (_web is not None and _PromptServer is not None and
        getattr(_PromptServer, "instance", None) is not None):
    _PromptServer.instance.routes.get("/melite/h3-chain-runs")(
        _h3_chain_runs_command)
    _PromptServer.instance.routes.get("/melite/h3-chain-checkpoints")(
        _h3_chain_checkpoints_command)


# ════════════════════════════════════════════════════════════════════════
# MeliteCollectLatents / MeliteListAt — the list door (F62)
# ════════════════════════════════════════════════════════════════════════

# The list door's pin ceiling: one pin per composed window, matching
# the h3 compose plane's own MAX_COMPOSED_WINDOWS (timelineContract)
# — a longer film is refused at the compose door, never here.
_LIST_DOOR_PINS = 32


class MeliteCollectLatents:
    """Collect N scalar LATENTs into ONE list, in pin order.

    The F62 door's front face: ComfyUI's prompt format wires ONE link
    per input pin (the engine's validate refuses any other list
    form), and a list-execution node (INPUT_IS_LIST, such as the
    refine handoff's chunk list) receives N members only when ONE
    producer emits them as a single list. This collector is that
    producer: N optional scalar pins in film order -> one list-typed
    LATENT output (OUTPUT_IS_LIST). Pin order IS member order; gaps
    refuse loud — film order is never guessed.
    """

    RETURN_TYPES = ("LATENT",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "collect"
    CATEGORY = "melite/film"

    @classmethod
    def INPUT_TYPES(cls):
        optional = {f"latent_{i}": ("LATENT",) for i in range(_LIST_DOOR_PINS)}
        return {"required": {}, "optional": optional}

    def collect(self, **kwargs):
        wired = [
            i for i in range(_LIST_DOOR_PINS) if kwargs.get(f"latent_{i}") is not None
        ]
        if not wired:
            raise ValueError(
                "MeliteCollectLatents wired no latents — connect at least latent_0 "
                "(pin order is member order; the first member is latent_0)"
            )
        if wired != list(range(len(wired))):
            missing = [
                f"latent_{i}" for i in range(wired[-1]) if i not in wired
            ]
            raise ValueError(
                f"MeliteCollectLatents has gaps ({', '.join(missing)}) — pin order "
                "is member order and film order never skips a member; rewire the "
                "list contiguously from latent_0"
            )
        return ([kwargs[f"latent_{i}"] for i in wired],)


class MeliteListAt:
    """Return ONE element of a LATENT list by film-order index.

    The F62 door: a list-producing node (an OUTPUT_IS_LIST execution
    such as the refine handoff's chunk list) is consumed whole by this
    node's INPUT_IS_LIST seat, and the chosen element leaves as a
    plain scalar LATENT — so per-window decode/save chains keep their
    own deterministic filenames while the producing node keeps its
    single-execution list semantics. Without this seat ComfyUI maps
    every downstream node over the whole list and one shared filename
    prefix suffixed by a counter is the only shape available.
    """

    INPUT_IS_LIST = True
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "at"
    CATEGORY = "melite/film"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "items": ("LATENT",),
                "index": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": _LIST_DOOR_PINS,
                        "tooltip": (
                            "The element to take, in the producing list's own "
                            "order (film order for the refine chunk list)."
                        ),
                    },
                ),
            }
        }

    def at(self, items, index):
        if not isinstance(items, list) or not items:
            raise ValueError(
                "MeliteListAt received no list — the items input consumes a "
                "list-producing LATENT output (an OUTPUT_IS_LIST node); a "
                "scalar LATENT has no element to take"
            )
        i = int(index) if not isinstance(index, list) else int(index[-1])
        if i < 0 or i >= len(items):
            raise ValueError(
                f"MeliteListAt index {i} is outside the {len(items)}-element list — "
                "the index names an element in the producing list's own order"
            )
        return (items[i],)


# ════════════════════════════════════════════════════════════════════════
# Registration
# ════════════════════════════════════════════════════════════════════════
NODE_CLASS_MAPPINGS = {
    "GLBPreview": GLBPreview,
    "GLBLoader": GLBLoader,
    "TypedModelDir": TypedModelDir,
    "KimodoModelDir": KimodoModelDir,
    "HYMotionModelDir": HYMotionModelDir,
    "SeeThroughModelDir": SeeThroughModelDir,
    "MotionPreview": MotionPreview,
    "MeliteUnload": MeliteUnload,
    "MeliteBoundary": MeliteBoundary,
    "MeliteConcatVideos": MeliteConcatVideos,
    "MeliteOverlapJoinVideos": MeliteOverlapJoinVideos,
    "MeliteCollectLatents": MeliteCollectLatents,
    "MeliteListAt": MeliteListAt,
    "MeliteFrameSheet": MeliteFrameSheet,
    "MeliteWaveform": MeliteWaveform,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GLBPreview": "🖼️ GLB Preview",
    "GLBLoader": "📁 Load GLB (dropdown)",
    "TypedModelDir": "📂 Model Directory (dropdown)",
    "KimodoModelDir": "🧍 Kimodo Model (dropdown)",
    "HYMotionModelDir": "🕺 HY-Motion Model (dropdown)",
    "SeeThroughModelDir": "👕 See-Through Model (dropdown)",
    "MotionPreview": "🏃 Motion Preview",
    "MeliteUnload": "🎬 Melite Unload (film boundary)",
    "MeliteBoundary": "🎬 Melite Boundary (pass seam)",
    "MeliteConcatVideos": "🎬 Melite Concat Videos (file tail)",
    "MeliteOverlapJoinVideos": "🎬 Melite Overlap Join Videos (file tail)",
    "MeliteCollectLatents": "🎬 Melite Collect Latents (list door)",
    "MeliteListAt": "🎬 Melite List At (list element door)",
    "MeliteFrameSheet": "🎞️ Melite Frame Sheet (view arm)",
    "MeliteWaveform": "〰️ Melite Waveform (view arm)",
}
