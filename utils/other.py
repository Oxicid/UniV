# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


import bpy
import blf
import typing
import contextlib
from mathutils import Vector
from itertools import groupby, pairwise


def get_aspect_ratio(umesh=None) -> float:
    """Aspect Y. Used for multiply by Y axis."""
    if umesh:
        # Aspect from checker
        for m in umesh.obj.modifiers:
            if isinstance(m, bpy.types.NodesModifier) and m.name.startswith("UniV Checker"):
                gn_mod = GN(m, print_missed_socket=True)
                if "Socket_1" in gn_mod:
                    mtl = gn_mod["Socket_1"]
                    if mtl:
                        for node in mtl.node_tree.nodes:
                            if node.bl_idname == "ShaderNodeTexImage":
                                image = node.image
                                if image:
                                    image_width, image_height = image.size
                                    if image_height:
                                        return image_width / image_height
                break
        # Aspect from material
        mtl = umesh.obj.active_material
        if mtl and getattr(mtl, "use_nodes", True):
            active_node = mtl.node_tree.nodes.active
            if active_node and active_node.bl_idname == "ShaderNodeTexImage":
                image = active_node.image
                if image:
                    image_width, image_height = image.size
                    if image_height:
                        return image_width / image_height
        return 1.0

    # Aspect from active area
    area = bpy.context.area
    if area and area.type == "IMAGE_EDITOR":
        space_data = area.spaces.active
        if space_data and space_data.image:
            image_width, image_height = space_data.image.size
            if image_height:
                return image_width / image_height
    else:
        # Aspect from VIEW3D
        for area in bpy.context.screen.areas:
            if not area.type == "IMAGE_EDITOR":
                continue
            space_data = area.spaces.active
            if space_data and space_data.image:
                image_width, image_height = space_data.image.size
                if image_height:
                    return image_width / image_height
    return 1.0


def get_active_image_size():
    area = bpy.context.area
    if area and area.type == "IMAGE_EDITOR":
        space_data = area.spaces.active
        if space_data and space_data.image:
            image_width, image_height = space_data.image.size
            if image_height:
                return image_width, image_height
    return None


def remove_univ_duplicate_modifiers(obj_, modifier_name, toggle_enable=False):
    if obj_.type != "MESH":
        return
    checker_modifiers_ = []
    for m_ in obj_.modifiers:
        if isinstance(m_, bpy.types.NodesModifier):
            if m_.name.startswith(modifier_name):
                if not toggle_enable:
                    if not m_.show_in_editmode:
                        m_.show_in_editmode = True
                    if not m_.show_viewport:
                        m_.show_viewport = True
                checker_modifiers_.append(m_)
    if len(checker_modifiers_) <= 1:
        return

    for m_ in checker_modifiers_[:-1]:
        obj_.modifiers.remove(m_)

    # Move to bottom
    for idx, m_ in enumerate(obj_.modifiers):
        if checker_modifiers_[-1] == m_:
            if len(obj_.modifiers) - 1 != idx:
                obj_.modifiers.move(idx, len(obj_.modifiers))
            return


T_mesh_select_modes = typing.Literal["VERT", "EDGE", "FACE"]


def get_select_mode_mesh() -> T_mesh_select_modes:
    mode = bpy.context.scene.tool_settings.mesh_select_mode
    if mode[0]:
        return "VERT"
    elif mode[1]:
        return "EDGE"
    else:
        return "FACE"


def set_select_mode_mesh(mode: T_mesh_select_modes):
    if get_select_mode_mesh() == mode:
        return
    if bpy.app.version < (5, 3, 0):
        bpy.ops.mesh.select_mode(use_extend=False, use_expand=False, type=mode, action="TOGGLE")
        return
    if mode == "VERT":
        bpy.context.tool_settings.mesh_select_mode[:] = True, False, False
    elif mode == "EDGE":
        bpy.context.tool_settings.mesh_select_mode[:] = False, True, False
    elif mode == "FACE":
        bpy.context.tool_settings.mesh_select_mode[:] = False, False, True
    else:
        raise TypeError(f"Mode: '{mode}' not found in ('VERT', 'EDGE', 'FACE')")


T_uv_select_modes = typing.Literal["VERT", "EDGE", "FACE", "ISLAND"]


def get_select_mode_uv() -> T_uv_select_modes:
    mode = bpy.context.scene.tool_settings.uv_select_mode
    if mode == "VERTEX":
        return "VERT"
    return mode  # noqa


def set_select_mode_uv(mode: T_uv_select_modes):
    if get_select_mode_uv() == mode:
        return
    if mode == "VERT":
        mode = "VERTEX"
    bpy.context.scene.tool_settings.uv_select_mode = mode


def blf_size(font_id, font_size):
    if bpy.app.version >= (3, 4):
        blf.size(font_id, font_size)
    else:
        blf.size(font_id, font_size, 72)


def get_max_distance_from_px(px_size: int, view: bpy.types.View2D):
    return (Vector(view.region_to_view(0, 0)) - Vector(view.region_to_view(0, px_size))).length


def get_areas_by_type(area_type: typing.Literal["VIEW_3D", "IMAGE_EDITOR"] = "IMAGE_EDITOR"):
    return (
        area
        for win in bpy.context.window_manager.windows
        for area in win.screen.areas
        if area.type == area_type
    )


def get_area_by_type(area_type: typing.Literal["VIEW_3D", "IMAGE_EDITOR"] = "IMAGE_EDITOR"):
    for a in get_areas_by_type(area_type):
        return a
    return None


def update_univ_panels():
    import itertools

    for image in itertools.chain(get_areas_by_type("VIEW_3D"), get_areas_by_type()):
        for reg in image.regions:
            if reg.type == "UI":
                if hasattr(reg, "active_panel_category"):
                    if reg.active_panel_category == "UniV":
                        reg.tag_redraw()
                else:
                    reg.tag_redraw()


@contextlib.contextmanager
def operator_context(layout, op_context):
    """Context manager that temporarily overrides the operator context.

    >>> with operator_context(layout, 'INVOKE_REGION_CHANNELS'):
    ...     layout.operator("anim.channels_delete")
    """

    orig_context = layout.operator_context
    layout.operator_context = op_context
    try:
        yield
    finally:
        layout.operator_context = orig_context


def event_to_string(event, text=""):
    if event.ctrl:
        text += "Ctrl + "
    if event.shift:
        text += "Shift + "
    if event.alt:
        text += "Alt + "
    return f"{text} Left Mouse "


T = typing.TypeVar("T")


def true_groupby(seq: list[T]) -> list[list[T]]:
    """Groups and returns only identical elements"""
    seq = seq.copy()
    sorted_groups: list[list[T]] = []
    while True:
        if len(seq) <= 1:
            break

        tar_val = seq.pop()
        groups: list[T] = []
        for i in range(len(seq) - 1, -1, -1):
            v = seq[i]
            if v == tar_val:
                groups.append(v)
                seq.pop(i)
        if groups:
            groups.append(tar_val)
            sorted_groups.append(groups)

    return sorted_groups


def all_contiguous_subgroups(seq):
    groups = []
    n = len(seq)
    for i in range(n):
        for j in range(i + 1, n + 1):
            groups.append(seq[i:j])
    return groups


def split_by_similarity(lst, key=None):
    """It differs from Group By in that groups are strictly separated and not reversed.
    true_groupby:        1,0,1,1 -> [1,1,1],[0]
    split_by_similarity: 1,0,1,1 -> [1],[0],[1,1]"""
    if key:
        return [list(group) for _, group in groupby(lst, key=key)]
    else:
        return [list(group) for _, group in groupby(lst)]

def groups_by_mask(lst, mask):
    """Split iterable by mask: 0,1,0,1,1 -> [1],[1,1]"""
    new_group = []
    for v, m in zip(lst, mask):
        if m:
            new_group.append(v)
        elif new_group:
            yield new_group
            new_group = []

    if new_group:
        yield new_group


def strip_by(seq, *, key):
    """
    x = []
    mask = []  # -> []

    x = [1]
    mask = [0]  # -> [-]
    mask = [1]  # -> [1]

    x =    [0,1,3,4]
    mask = [1,0,0,1]  # -> [0,1,3,4]
    mask = [1,0,0,0]  # -> [0,1,-,-]
    mask = [0,0,1,0]  # -> [-,-,3,-]
    mask = [0,0,0,0]  # -> [-,-,-,-]
    """
    for start, v in enumerate(seq):
        if key(v):
            end = -1
            for end in range(len(seq) - 1, start - 1, -1):
                if key(seq[end]):
                    end += 1
                    break
            return seq[start:end]
    else:
        return []


def reshape_to_pair(lst: list[Vector]) -> list[tuple[Vector, Vector]]:
    return list(zip(*[iter(lst)] * 2))  # noqa

def splitshift(seq: typing.Iterable[T]):
    it = iter(seq)
    try:
        start_elem = curr_elem = next(it)
        next_elem = next(it)
    except StopIteration:
        return

    yield curr_elem, next_elem
    curr_elem = next_elem

    for next_elem in it:
        yield curr_elem, next_elem
        curr_elem = next_elem

    yield next_elem, start_elem

def splitshift_fast(seq: list):
    if len(seq) >= 2:
        yield from pairwise(seq)
        yield seq[-1], seq[0]

def load_lib(
    lib_name: str,
    expected_version,
    root_path=None,
    lib_ext: typing.Literal["dll", "so", "dylib"] | None = None,
    load_from_tmp=True
):
    import glob
    import time
    import shutil
    import tempfile
    import traceback
    from ctypes import CDLL
    from pathlib import Path

    lib_prefix = ""
    if lib_ext is None:
        import platform

        system = platform.system()
        if system == "Windows":
            lib_ext = "dll"
        elif system == "Darwin":
            lib_ext = "dylib"
        else:
            lib_ext = "so"
            lib_prefix = "lib"

    if root_path is None:
        root_path = Path(__file__).parent.parent.parent
    else:
        root_path = Path(root_path)

    # search 'univ' folder
    univ_dir = None
    for upath in root_path.iterdir():
        if upath.is_dir():
            name = upath.name.lower()
            if name.startswith("univ") and name != "univ_pro":
                univ_dir = upath
                break

    assert univ_dir is not None, f"No directory starting with 'univ' found in {root_path!r}"

    # recursive search lib
    start_name = f"{lib_prefix}{lib_name}"
    lib_filename = f"{start_name}.{lib_ext}"

    if load_from_tmp:
        # Get lib from tempfile first.
        tmpdir = Path(tempfile.gettempdir())
        tmp_pattern = str(tmpdir / start_name) + f"_*.{lib_ext}"

        for tmp_candidate in glob.glob(tmp_pattern):
            try:
                lib = CDLL(str(tmp_candidate))
                if not hasattr(lib, "version"):
                    continue

                if lib.version() != expected_version:
                    continue

                # print(f"UniV: Load Lib: Load from temp dir: {tmp_candidate!r}")
                return lib
            except:  # noqa
                pass

    candidates = list(univ_dir.rglob(lib_filename))

    lib = None
    last_err = None

    for i, upath in enumerate(candidates):
        orig_upath = upath
        try:
            if load_from_tmp:
                # Store library to tempfile, to avoid remove/reinstall lock.
                current_time = time.strftime("%Y%m%d-%H%M%S")
                if i:
                    current_time += f"_{i}"  # For avoid additional conflicts.

                temp_lib_filename = f"{start_name}_{current_time}.{lib_ext}"
                tmp = tmpdir / temp_lib_filename  # noqa
                try:
                    shutil.copy2(upath, tmp)
                    upath = tmp  # Replace with temp file, other else load from addon directory.
                except:  # noqa
                    print(
                        f"UniV: Load Lib: Cant copy {lib_name!r} library to temp folder, "
                        f"for avoid locking when reload/remove addon."
                    )
                    traceback.print_exc()

            # Load Lib.
            lib = CDLL(str(upath))
            if lib.version() != expected_version:
                print(
                    f"UniV: Load Lib: File {orig_upath!r} has incompatible version {lib.version()!r}, "
                    f"expected {expected_version!r}."
                )
                continue

            break
        except OSError as e:
            last_err = e

    if lib is None:
        raise OSError(
            f"Could not load {lib_filename}. Tried: {candidates!r}\nLast error: {last_err}"
        )
    return lib


class GN:
    def __init__(self, mod, print_missed_socket=False):
        self.mod = mod
        self.print_error = print_missed_socket

    def _missed_socket_print(self, exist, name):
        if not exist and self.print_error:
            import inspect

            caller_func_name = inspect.currentframe().f_back.f_back.f_code.co_name
            print(
                f"UniV: {caller_func_name}: Socket {name!r} in {self.mod.name!r} modifier was changed."
            )

    if bpy.app.version >= (5, 2, 0):

        def __contains__(self, name: str):
            exist = hasattr(self.mod.properties.inputs, name)
            self._missed_socket_print(exist, name)
            return exist

        def __setitem__(self, name: str, val):
            getattr(self.mod.properties.inputs, name).value = val

        def __getitem__(self, name: str):
            return getattr(self.mod.properties.inputs, name).value

    elif bpy.app.version >= (4, 0, 0):

        def __contains__(self, name: str):
            exist = name in self.mod
            self._missed_socket_print(exist, name)
            return exist

        def __setitem__(self, name: str, val):
            self.mod[name] = val

        def __getitem__(self, name: str):
            return self.mod[name]

    else:

        def __contains__(self, name: str):
            exist = name.replace("Input", "Socket", 1) in self.mod
            self._missed_socket_print(exist, name)
            return exist

        def __setitem__(self, name: str, val):
            self.mod[name.replace("Input", "Socket", 1)] = val

        def __getitem__(self, name: str):
            return self.mod[name.replace("Input", "Socket", 1)]


def pprint_type(instance, ignore_fn=True):

    class_name = type(instance).__qualname__
    super_class = type(instance).mro()[1]

    print(f"class {class_name}({super_class.__module__}.{super_class.__qualname__}):")

    exclude = {"hide", "mute", "select", "show_options", "show_preview", "show_texture", "use_custom_color", "inputs",
"internal_links", "outputs", "panel_states", "color", "bl_height_default", "bl_height_max", "bl_height_min",
"bl_width_default", "bl_width_max", "bl_width_min", "height", "width", "hops", "parent", "rna_type", "bl_description",
"bl_icon", "bl_idname", "bl_label", "bl_static_type", "color_tag", "label", "name", "type",
"warning_propagation", "dimensions", "location", "location_absolute"} # fmt: skip

    attrs_with_types: list[tuple[str, type]] = []
    for attr in sorted(dir(instance)):
        if attr in exclude:
            continue
        if ignore_fn and issubclass(type(getattr(instance, attr)), bpy.types.bpy_func):
            continue

        attrs_with_types.append((attr, type(getattr(instance, attr))))
    attrs_with_types.sort(key=lambda a: a[0])
    attrs_with_types.sort(
        key=lambda a: (
            "Z" if issubclass(a[1], bpy.types.bpy_func) else "." + a[1].__qualname__.lower()
        )
    )

    for attr_with_type in attrs_with_types:
        attr, typ = attr_with_type
        if attr == "bl_rna" or attr.startswith("__"):
            continue

        if not issubclass(typ, bpy.types.bpy_func):
            print(f"""{" "*4}{attr}: {typ.__qualname__}""")
        else:
            print(f"    def {attr}(self, *args, **kwargs): ...")
