# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
import rna_keymap_ui  # type: ignore[import-untyped]

from . import utils
from . import utypes
from .utils import ENUM
from . import keymaps
from bpy.props import *

UV_LAYERS_ENABLE = True

from importlib.util import find_spec

univ_pro = find_spec(f"{__package__}.univ_pro") is not None
del find_spec


def prefs() -> "UNIV_AddonPreferences":
    return bpy.context.preferences.addons[__package__].preferences


def univ_settings() -> "UNIV_AddonPreferences":
    return bpy.context.preferences.addons[__package__].preferences


def force_debug():
    return prefs().debug == "FORCE"


def debug():
    return prefs().debug == "ENABLED"


def stable():
    return prefs().mode == "STABLE"


def experimental():
    return prefs().mode == "EXPERIMENTAL"


def _update_fastapi(_self, _context):
    from . import fastapi

    if prefs().use_fastapi:
        fastapi.FastAPI.load()
    else:
        fastapi.FastAPI.close()


def _update_size_x(self, context):
    pref = univ_settings()
    if pref.lock_size and pref.size_y != pref.size_x:
        pref.size_y = pref.size_x
    _update_drawer_2d_enable(self, context)


def _update_size_y(self, context):
    pref = univ_settings()
    if pref.lock_size and pref.size_x != pref.size_y:
        pref.size_x = pref.size_y
    _update_drawer_2d_enable(self, context)  # TODO: Move to transform instead update.


def _update_lock_size(self, context):
    pref = univ_settings()
    if pref.lock_size and pref.size_y != pref.size_x:
        pref.size_y = pref.size_x
        _update_drawer_2d_enable(self, context)


def update_panel(_self, _context):
    from .ui import UNIV_PT_General_VIEW_3D as Panel
    from .ui import UNIV_PT_TD_PresetsManager_VIEW3D as PresetPanel

    if Panel.bl_category != prefs().panel_3d_view_category:
        try:
            for panel in (Panel, PresetPanel):
                if "bl_rna" in panel.__dict__:
                    bpy.utils.unregister_class(panel)

                panel.bl_category = prefs().panel_3d_view_category
                bpy.utils.register_class(panel)
        except:  # noqa
            print(f"UniV: Updating Panel View 3D category has failed:\n")
            import traceback

            traceback.print_exc()


def _update_drawer_2d_enable(self, context):
    from . import draw

    if self.overlay_2d_show_uv_stretch != "NONE":
        if context.area.ui_type == "UV":
            context.space_data.uv_editor.show_stretch = False
    draw.Drawer2D.update_data(self, context)


def _update_drawer_3d_enable(self, context):
    from . import draw

    draw.Drawer3D.update_data(self, context)


def _update_overlay_2d_uv_stretch_color(self, context):
    from . import draw

    draw.shaders.Shaders.init_stretch_area()
    draw.shaders.Shaders.init_stretch_angle()
    draw.shaders.Shaders.init_flipped_face()
    draw.Drawer2D.update_data(self, context)

def _update_overlay_3d_uv_face_color(self, context):
    from . import draw

    draw.shaders.Shaders.init_flat_shading_uniform_color()
    draw.Drawer3D.update_data(self, context)

def _update_trim_system(_self, _context):
    from . import draw

    if not draw.TrimDrawer.pause:
        draw.TrimDrawer.register()


def _update_uv_layers_show(_self, _context):
    from .operators.misc import UNIV_OT_UV_Layers_Manager

    if _self.uv_layers_show:
        if not any(
            handler is UNIV_OT_UV_Layers_Manager.univ_uv_layers_update
            for handler in bpy.app.handlers.depsgraph_update_post
        ):
            bpy.app.handlers.depsgraph_update_post.append(
                UNIV_OT_UV_Layers_Manager.univ_uv_layers_update
            )
        from . import ui

        ui.REDRAW_UV_LAYERS = True
    else:
        for handler in reversed(bpy.app.handlers.depsgraph_update_post):
            if handler is UNIV_OT_UV_Layers_Manager.univ_uv_layers_update:
                bpy.app.handlers.depsgraph_update_post.remove(handler)


def _update_uv_layers_name(_self, context):
    if UV_LAYERS_ENABLE:
        settings = univ_settings()
        idx = settings.uv_layers_active_idx
        uv_name = settings.uv_layers_presets[idx].name
        for obj in context.selected_objects:
            if obj.type == "MESH":
                uvs = obj.data.uv_layers
                if len(obj.data.uv_layers) >= idx + 1:
                    if uvs[idx].name != uv_name:
                        uvs[idx].name = uv_name
        from .operators.misc import UNIV_OT_UV_Layers_Manager

        UNIV_OT_UV_Layers_Manager.update_uv_layers_props()


def _update_uv_layers_active_idx(self, context):
    if UV_LAYERS_ENABLE:
        is_edit = bpy.context.mode == "EDIT_MESH"
        if is_edit:
            objects = context.objects_in_mode_unique_data
        else:
            objects = (obj_ for obj_ in context.selected_objects if obj_.type == "MESH")

        idx = self.uv_layers_active_idx
        for obj in objects:
            uvs = obj.data.uv_layers
            if len(obj.data.uv_layers) >= idx + 1:
                if not uvs[idx].active:
                    uvs[idx].active = True
        if prefs().enable_uv_layers_sync_borders_seam and is_edit:
            area = bpy.context.area
            if area:
                if area.type == "VIEW_3D":
                    bpy.ops.mesh.univ_seam_border_simple()  # noqa
                else:
                    bpy.ops.uv.univ_seam_border_simple()  # noqa

        from .operators.misc import UNIV_OT_UV_Layers_Manager

        UNIV_OT_UV_Layers_Manager.update_uv_layers_props()


units = (
    ("cm", "Centimeter", ""),
    ("m", "Meter", ""),
    ("km", "Kilometer", ""),
    ("in", "Inch", ""),
    ("ft", "Foot", ""),
    ("yd", "Yard", ""),
    ("mi", "Mile", ""),
)


def _set_transform_texel_unit(self, new_val, curr_val, _is_set):
    if new_val == curr_val:
        return new_val

    old_unit = units[curr_val][0]
    new_unit = units[new_val][0]

    self.texel = utils.unit_conversion(self.texel, new_unit, old_unit)
    return new_val


def _set_transform_preset_texel_unit(self, new_val, curr_val, _is_set):
    if new_val == curr_val:
        return new_val

    old_unit = units[curr_val][0]
    new_unit = units[new_val][0]

    self.texel = utils.unit_conversion(self.texel, new_unit, old_unit)
    return new_val


def _update_color_mode(_self, _context):
    from .icons import icons

    icons.register_icons_()
    icons.register_ws_icons_()


checker_generated_types = [("UV_GRID", "Grid", ""), ("COLOR_GRID", "Color Grid", "")]
if univ_pro:
    checker_generated_types.extend(
        (("SIMPLE_GRID", "Simple Grid", ""), ("GRAVITY", "Gravity", ""), ("ATLUX", "Atlux", ""))
    )

# NOTE: Not use underscore in palettes (need implement for avoid name conflict)
# NOTE: Not use numbers in palettes name
palettes = ("DEFAULT", "RAINBOW", "GOLDEN", "GAMBIT")


def get_checker_colors():
    checker_colors_ = []
    for name, col in vars(utypes.Colors).items():
        if name.startswith("_separator"):
            checker_colors_.append(None)
        elif not name.startswith("_"):
            if not hasattr(col, "__len__"):
                print(f"UniV: Attribute {name!r} not sequence and was skipped.")
                continue

            if len(col) != 3:
                print(f"UniV: Expected size 3, given {len(col)}. Color: {name} - {col}")
                continue
            checker_colors_.append(name)
    return tuple(checker_colors_)


checker_colors_seq = get_checker_colors()

_udim_source = [
    ("CLOSEST_UDIM", "Closest UDIM", "Pack islands to closest UDIM"),
    (
        "ACTIVE_UDIM",
        "Active UDIM",
        "Pack islands to active UDIM image tile or UDIM grid tile where 2D cursor is located",
    ),
]

copy_to_layers_uv_channels_items_from = [
    ("0", "Active", ""),
    ("1", "1", ""),
    ("2", "2", ""),
    ("3", "3", ""),
    ("4", "4", ""),
    ("5", "5", ""),
    ("6", "6", ""),
    ("7", "7", ""),
    ("8", "8", ""),
]

copy_to_layers_uv_channels_items_to = copy_to_layers_uv_channels_items_from.copy()
copy_to_layers_uv_channels_items_to[0] = ("0", "Other", "")

_is_360_pack = bpy.app.version >= (3, 6, 0)
if _is_360_pack:
    _udim_source.append(
        ("ORIGINAL_AABB", "Original BBox", "Pack to starting bounding box of islands")
    )


# noinspection PyTypeHints
class UNIV_TrimPreset(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="Trim")
    color: FloatVectorProperty(
        name="Color",
        default=(0.9, 0, 0),
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        update=_update_trim_system,
    )
    # flags: IntProperty(name="Flags", default=0)
    visible: BoolProperty(name="Hidden", default=True, update=_update_trim_system)

    x: FloatProperty(name="X", default=0, min=0, max=1, update=_update_trim_system)
    y: FloatProperty(name="Y", default=0, min=0, max=1, update=_update_trim_system)
    width: FloatProperty(name="Width", default=1, min=0.002, max=1, update=_update_trim_system)
    height: FloatProperty(name="Height", default=0.25, min=0.002, max=1, update=_update_trim_system)

    def to_bbox(self):
        from . import utypes

        return utypes.BBox(self.x, self.x + self.width, self.y, self.y + self.height)

    def from_bbox(self, bb):
        self.x = bb.xmin
        self.y = bb.ymin

        self.width = bb.width
        self.height = bb.height

    def get_cursor_size(self):
        min_size = min(self.width, self.height)
        return min(min_size / 3, 0.01)

    def get_index(self):
        for i, t in enumerate(prefs().get_active_trim_slot().trims_preset):
            if t == self:
                return i
        return -1


# noinspection PyTypeHints
class UNIV_TrimPresetsSlot(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="Trim Preset")
    active_trim_index: IntProperty(min=0, max=200, update=_update_trim_system)
    trims_preset: CollectionProperty(name="Trims Preset", type=UNIV_TrimPreset)
    # material_association: StringProperty(name="Material Association", default="")
    # texture_association: StringProperty(name="Texture Association", default="")


# noinspection PyTypeHints
class UNIV_TexelPreset(bpy.types.PropertyGroup):
    if bpy.app.version >= (5, 0, 0):
        unit: EnumProperty(
            name="Unit", default="m", items=units, set_transform=_set_transform_preset_texel_unit
        )
    else:
        unit: EnumProperty(name="Unit", default="m", items=units)

    texel: FloatProperty(name="Texel", default=512, min=0.01, max=850_000)
    size_x: EnumProperty(name="Size X", default="2048", items=utils.resolutions)
    size_y: EnumProperty(name="Size Y", default="2048", items=utils.resolutions)


# noinspection PyTypeHints
class UNIV_UV_Layers(bpy.types.PropertyGroup):
    name: StringProperty(name="UVMap", update=_update_uv_layers_name)
    flag: IntProperty(name="Flag", default=0, min=0, max=3)


# noinspection PyTypeHints
class ExcludedOperator(bpy.types.PropertyGroup):
    idname: StringProperty()

# fmt: off
# noinspection PyTypeHints
class UNIV_OperatorsSettings(bpy.types.PropertyGroup):
    Align_use_trims: BoolProperty(name="Use trim for Align", default=True,
                                  description="Allows ignoring the Trim System for the `Align` operator.")

# fmt: on

# fmt: off
# noinspection PyTypeHints
class UNIV_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    # Settings
    # ================================================================================

    # Global Settings
    size_x: EnumProperty(name="X", default="2048", items=utils.resolutions, update=_update_size_x)
    size_y: EnumProperty(name="Y", default="2048", items=utils.resolutions, update=_update_size_y)
    lock_size: BoolProperty(name="Lock Size", default=True, update=_update_lock_size)


    # Checker Texture
    checker_toggle: EnumProperty(name="Toggle", default="TOGGLE", items=ENUM("TOGGLE", "OVERWRITE"),
                                           description="Off/On checker modifier")
    checker_generated_type: EnumProperty(name="Texture Type", default="UV_GRID", items=checker_generated_types)
    checker_colors: EnumProperty(name="Color", default="red", items=ENUM(*checker_colors_seq))

    checker_offset: IntProperty(name="Offset", min=0, max=15, default=0)
    checker_thickness: IntProperty(name="Thickness", min=0, max=15, default=0)
    checker_frequency: IntProperty(name="Frequency", min=0, max=15, default=2)
    checker_palettes: EnumProperty(name="Palettes", items=ENUM(*palettes))

    # Texel Settings
    use_texel: BoolProperty(name="Use Texel", default=False, description="Set Texel from global values in operators")
    if bpy.app.version >= (5, 0, 0):
        texel_unit: EnumProperty(name="Unit", default="m", items=units, set_transform=_set_transform_texel_unit)
    else:
        texel_unit: EnumProperty(name="Unit", default="m", items=units)
    texel: FloatProperty(name="Texel Density", default=512, min=0.01, max=850_000, precision=1,
                                 description="The number of texture pixels (texels) per unit surface area in 3D space.")
    active_td_index: IntProperty(min=0, max=8, options={"SKIP_SAVE"})
    texels_presets: CollectionProperty(name="TD Presets", type=UNIV_TexelPreset)

    texture_physical_size: FloatVectorProperty(name="TD from Physical Size", default=(2.5, 0.0), min=0.0,
                                                    soft_max=6, size=2, subtype="TRANSLATION")

    # Trim System
    use_trims: BoolProperty(name="Use Trim System", default=False, update=_update_trim_system, description="""
Some operators, can interact with trims:
    Drag [Alt+LMB] - supports snapping and wrapping to trims (hold Ctrl or Shift)
    Fit / Fill - supports wrapping to trims
    Set Cursor [Ctrl+Shift+MMB] - in addition to snapping the cursor to trims, sets the target trim as active
    QuickSnap [V, Alt+V] - supports snapping to trims

    TODO: Hotspot in the near future"""
                            )
    trims_presets_slots: CollectionProperty(name="Trims Presets Slots", type=UNIV_TrimPresetsSlot)
    active_trim_slot_index: IntProperty(min=0, max=64, update=_update_trim_system)

    trim_line_width: FloatProperty(name="Line Width", default=1.5, min=0.5, soft_min=1, soft_max=2, max=4, update=_update_trim_system)
    trim_line_opacity: FloatProperty(name="Line Opacity", default=0.5, min=0.0, max=1, update=_update_trim_system)
    trim_tris_opacity: FloatProperty(name="Filled Opacity", default=0.05, min=0.0, soft_max=0.5, max=1.0, update=_update_trim_system)

    # Drawer
    overlay_2d_enable: BoolProperty(name="Overlay 2D", default=True, update=_update_drawer_2d_enable)
    overlay_3d_enable: BoolProperty(name="Overlay 3D", default=True, update=_update_drawer_3d_enable)

    # Colors 2D
    overlay_2d_show_uv_edge_seam: BoolProperty(name="Show Seams", default=True, update=_update_drawer_2d_enable)
    overlay_2d_uv_edge_seam_color: FloatVectorProperty(name="Edge Seam", default=(0.8, 0.0, 0.0, 0.35),
        min=0.0, max=1.0, size=4, subtype="COLOR"
    )
    overlay_2d_uv_seam_edge_pixelize: BoolProperty(name="Pixelate Edge Seam", default=False, update=_update_drawer_2d_enable,
        description="Render UV seams lines as aliased, so only perfectly axis-aligned edges stay crisp. "
                    "It works when Global Size is <= 512.")

    overlay_2d_show_uv_constraints: BoolProperty(name="Show Constraints", default=True, update=_update_drawer_2d_enable)
    overlay_2d_uv_edge_h_constraints_color: FloatVectorProperty(name="H-Constr", default=(0.85, 1.0, 0.0, 0.15),
        min=0.0, max=1.0, size=4, subtype="COLOR"
    )
    overlay_2d_uv_edge_v_constraints_color: FloatVectorProperty(name="V-Constr", default=(0.1, 0.1, 0.8, 0.35),
        min=0.0, max=1.0, size=4, subtype="COLOR"
    )
    overlay_2d_uv_edge_d_constraints_color: FloatVectorProperty(name="D-Constr", default=(0.0, 0.9, 0.1, 0.45),
        min=0.0, max=1.0, size=4, subtype="COLOR"
    )

    overlay_2d_show_uv_padding: BoolProperty(name="Show Padding", default=True, update=_update_drawer_2d_enable)
    overlay_2d_is_half_padding: BoolProperty(name="Half Padding", default=True, update=_update_drawer_2d_enable)
    overlay_2d_uv_padding_color: FloatVectorProperty(name="Padding", default=(0.6, 0.6, 0.6, 0.01),
        min=0.0, max=1.0, size=4, subtype="COLOR"
    )

    overlay_2d_show_uv_stretch: EnumProperty(name="Show Stretch",
                                             default="AREA", items=ENUM("NONE", "AREA", "ANGLE"), update=_update_drawer_2d_enable)
    overlay_2d_uv_stretch_color_small: FloatVectorProperty(name="Small", default=(1.0, 0.0, 0.0, 0.15),
                                                           min=0.0, max=1.0, size=4, subtype="COLOR", update=_update_overlay_2d_uv_stretch_color)
    overlay_2d_uv_stretch_color_neutral: FloatVectorProperty(name="Neutral", default=(0.0, 0.0, 0.0, 0.0),
                                                             min=0.0, max=1.0, size=4, subtype="COLOR", update=_update_overlay_2d_uv_stretch_color)
    overlay_2d_uv_stretch_color_large: FloatVectorProperty(name="Large", default=(0.0, 0.0, 1.0, 0.15),
                                                           min=0.0, max=1.0, size=4, subtype="COLOR", update=_update_overlay_2d_uv_stretch_color)

    overlay_2d_show_uv_flipped_face: BoolProperty(name="Show Flipped Faces", default=True, update=_update_overlay_2d_uv_stretch_color)
    overlay_2d_uv_flipped_face_color: FloatVectorProperty(name="Flipped Face", default=(1.0, 0.0, 0.0, 0.55),
        min=0.0, max=1.0, size=4, subtype="COLOR", update=_update_overlay_2d_uv_stretch_color
    )

    # Colors 3D
    overlay_3d_uv_vert_color: FloatVectorProperty(name="UV Select Vert", default=(1.0, 1.0, 1.0, 0.28),
        min=0.0, max=1.0, size=4, subtype="COLOR"
    )
    overlay_3d_uv_edge_color: FloatVectorProperty(name="UV Select Edge", default=(0.82, 0.82, 0.82, 0.72),
        min=0.0, max=1.0, size=4, subtype="COLOR"
    )
    overlay_3d_uv_face_color: FloatVectorProperty(name="UV Select Face", default=(0.0, 0.196, 1.0, 0.75),
        min=0.0, max=1.0, size=4, subtype="COLOR", update=_update_overlay_3d_uv_face_color
    )
    overlay_toggle_xray: BoolProperty(name="Toggle X-Ray", default=True,
        description="Shows faces through geometry. Vertices and edges are always visible in this mode, otherwise they are not visible.")

    # UV Layer
    uv_layers_show: BoolProperty(name="Show UV Layers in Panel", default=True, update=_update_uv_layers_show)

    uv_layers_active_idx: IntProperty(name="Active UV index", min=0, max=7, default=0,
                                      update=_update_uv_layers_active_idx, options={"SKIP_SAVE"})
    uv_layers_active_render_idx: IntProperty(name="Active uv render index",
                                             min=-1, max=7, default=-1, options={"SKIP_SAVE"})
    uv_layers_presets: CollectionProperty(name="UV Layers", type=UNIV_UV_Layers, options={"SKIP_SAVE"})

    copy_to_layers_from: EnumProperty(name="From", default="0", items=copy_to_layers_uv_channels_items_from)
    copy_to_layers_to: EnumProperty(name="To", default="0", items=copy_to_layers_uv_channels_items_to)

    # Pack Settings
    if "NOT_BL_EXT":
        use_uvpm: BoolProperty(name="Use UVPackmaster", default=False)
    shape_method: EnumProperty(name="Shape Method", default="CONCAVE",
                               items=(("CONCAVE", "Exact", "Uses exact geometry"),
                                      ("AABB", "Fast", "Uses bounding boxes"))
                               )
    scale: BoolProperty(name="Scale", default=True, description="Scale islands to fill unit square")
    rotate: BoolProperty(name="Rotate", default=True, description="Rotate islands to improve layout")
    rotate_method: EnumProperty(name="Rotation Method", default="CARDINAL",
                                items=(
                                    ("ANY", "Any", "Any angle is allowed for rotation"),
                                    ("AXIS_ALIGNED", "Orient", "Rotated to a minimal rectangle, either vertical or horizontal"),
                                    ("CARDINAL", "Step 90", "Only 90 degree rotations are allowed")

                                ))

    pin: BoolProperty(name="Lock Pinned Islands", default=False,
                      description="Constrain islands containing any pinned UV's")
    pin_method: EnumProperty(name="Lock Method", default="LOCKED",
                             items=(
                                 ("LOCKED", "All", "Pinned islands are locked in place"),
                                 ("ROTATION_SCALE", "Rotation and Scale", "Pinned islands will translate only"),
                                 ("ROTATION", "Rotation", "Pinned islands won't rotate"),
                                 ("SCALE", "Scale", "Pinned islands won't rescale")))

    merge_overlap: BoolProperty(name="Lock Overlaps", default=False)
    udim_source: EnumProperty(name="Pack to", default="CLOSEST_UDIM", items=_udim_source)

    padding: IntProperty(name="Padding", default=8, min=0, soft_min=2, soft_max=32, max=64, step=2, update=_update_drawer_2d_enable,
                         subtype="PIXEL", description="Space between islands in pixels.\n\n"
                                                      "Formula for converting the current Padding implementation to Margin:\n"
                                                      "Margin = Padding / 2 / Texture Size\n\n"
                                                      "Optimal value for UV padding:\n"
                                                      "256 = 1  px\n"
                                                      "512 = 2-3 px\n"
                                                      "1024 = 4-5 px\n"
                                                      "2048 = 8-10 px\n"
                                                      "4096 = 16-20 px\n"
                                                      "8192 = 32-40 px\t")

    align_mode: EnumProperty(name="Align Mode", default="ALIGN", items=(
        ("ALIGN", "Align", "Align", "EMPTY_SINGLE_ARROW", 0),
        None,
        ("ALIGN_TO_CURSOR", "Align to cursor", "Align to cursor", "ORIENTATION_CURSOR", 2),
        ("ALIGN_TO_CURSOR_UNION", "Align to cursor union", "Align to cursor union", "EVENT_U", 3),
        ("INDIVIDUAL", "Individual", "Individual Align", "PIVOT_INDIVIDUAL", 4),
        None,
        ("MOVE", "Move ", "Move in Island Mode.", "ORIENTATION_VIEW", 5),
        ("ALIGN_BY_ANGLE", "Align by Angle", "HV applies align by edge angle in Island mode.", "GIZMO", 6),
        ("COLLECT", "Collect", "Collect in Island mode when press Center.", "CURSOR", 7),
    ))

    align_island_mode: EnumProperty(name="Island Mode", default="FOLLOW", items=(
        ("FOLLOW", "Follow", "", "EVENT_F", 0),
        ("ISLAND", "Island", "", "UV_ISLANDSEL", 1),
        ("VERTEX", "Vertex", "", "VERTEXSEL", 2)
    ))

    batch_inspect_flags: IntProperty(name="Batch Inspect Tags", min=0,
                                     default=__import__(__package__.replace("preferences", "") + ".operators.uv_inspect",
                                                        fromlist=["uv_inspect"]).Inspect.default_value_for_settings()
                                     )

    # ================================================================================

    tab: EnumProperty(items=ENUM("GENERAL", ("UI", "UI"), "KEYMAPS", "INFO"),default="GENERAL")
    debug: EnumProperty(name="Debug", items=ENUM("DISABLED", "ENABLED", "FORCE"), default="DISABLED")
    mode: EnumProperty(name="Mode", items=ENUM("STABLE", "EXTENDED", "EXPERIMENTAL"), default="EXTENDED")

    if "NOT_BL_EXT":
        use_fastapi: BoolProperty(
            default=True,
            name="Use FastAPI",
            update=_update_fastapi,
            description="The FastAPI library is written in a low-level programming language and is typically 50–100 times faster.\n"
            "It is well-suited for draw systems, as well as for UV parameterization in solvers and other CPU-bound functions.\n\n"
            "After enabling the library, it is strongly recommended to test it to avoid crashes.\n"
            "The library uses low-level access to data, whose structures may change.\n"
            "It is also not recommended to enable FastAPI for alpha or beta versions.\n\n"
            "For the library to work, place univ_fastapi.dll / libuniv_fastapi.so in the add-on folder"
            )

    use_csa_mods: bpy.props.BoolProperty(default=True,
                                         name="Use Modifier Keys",
                                         description="Enable behavior changes based on Ctrl, Shift, and Alt keys when invoking the operator"
                                         )

    snap_points_default: EnumProperty(name="Default Snap Points",
                                      items=(
                                          ("ALL", "All", ""),
                                          ("FOLLOW_MODE", "Follow Mode", "Follow the selection mode, VERTEX mode remains always")
                                      ),
                                      default="FOLLOW_MODE",
                                      description="Default Snap Points for QuickSnap")

    # ----------
    color_mode: EnumProperty(name="Color Mode",
                             items=ENUM("COLOR", ("MONO", "Monochrome")),
                             default="COLOR",
                             update=_update_color_mode)

    icon_scale: FloatProperty(name="Icon Scale", default=1.0, min=1.0, soft_max=1.25, max=2.0)

    icon_size: EnumProperty(name="Icon Size", items=ENUM("32", "64", "128", "256"), default="32")
    icon_antialiasing: EnumProperty(name="Anti-Aliasing",
                                    items=ENUM(("1", "x1"), ("2", "x2"), ("4", "x4"), ("8", "x8")),
                                    default="4")

    # NOTE: The prefixes "icon + [mono | colored | common]" must be used to specify whether,
    #  a default value should be included when generating icons.
    # Mono
    icon_mono_green: FloatVectorProperty(name="Green",
                                         # 8bc6a1
                                         subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.258181, 0.564712, 0.3564003, 1))

    icon_mono_gray: FloatVectorProperty(name="Grey Color",
                                        # c7c7c7
                                        subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.5711, 0.5711, 0.5711, 1))

    # Colored
    icon_colored_violet: FloatVectorProperty(name="Violet",
                                             # 7d87ff
                                             subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.20505, 0.24228, 1, 1))

    icon_colored_cian: FloatVectorProperty(name="Cian",
                                           # 62cdf9
                                           subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.1221, 0.6105, 0.9473, 1))

    icon_colored_purple: FloatVectorProperty(name="Purple",
                                             # dc87ff
                                             subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.71569, 0.24228, 1, 1))

    icon_colored_pink: FloatVectorProperty(name="Pink",
                                           # ff87a9
                                           subtype="COLOR", size=4, min=0.0, max=1.0, default=(1, 0.24228, 0.396755, 1))
    # Common
    icon_common_white: FloatVectorProperty(name="White Color",
                                          subtype="COLOR", size=4, min=0.0, max=1.0, default=(1, 1, 1, 1))  # ffffff

    icon_common_select_arrow: FloatVectorProperty(name="Select Arrow Color",
                                                 # ececec
                                                 subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.83879, 0.83879, 0.83879, 1))

    # ----------

    km_show_only_error: BoolProperty(name="Show Only Error", default=False)

    km_name_filter: StringProperty(name="Search by Name", default="", options={"TEXTEDIT_UPDATE"})
    km_key_filter: StringProperty(name="Search by Key-Binding", default="", options={"TEXTEDIT_UPDATE"})

    split_toggle_uv_by_cursor: BoolProperty(name="Split ToggleUV by Mouse Cursor", default=False)
    show_split_toggle_uv_button: BoolProperty(name="Show Split ToggleUV Button", default=False)
    show_view_3d_panel: BoolProperty(name="Show View 3D Panel", default=True)
    panel_3d_view_category: StringProperty(name="Panel 3D View Category", description="Enter a name for the panel category",
                                           default="UniV", update=update_panel)
    # enable_uv_name_controller: BoolProperty(name="Enable UV name controller", default=False)
    enable_uv_layers_sync_borders_seam: BoolProperty(name="Enable sync Border Seam", default=True)
    seams_to_sharps: BoolProperty(name="Seams to Sharps", default=False)  # For Angle and Border operator.

    invert_toggle_logic: BoolProperty(name="Invert Toggle Logic", default=False,
        description="When the selected elements contain both marked/unmarked or pinned/unpinned elements, "
                    "enabling this option will set the boolean value to False.")
    isolate_hide_full_unsel_first: BoolProperty(name="Hide Full Unselected Mesh First", default=True,
            description="Isolation runs in two passes. Fully deselected meshes are hidden first. "
                        "Running it again also hides deselected islands in meshes with selected faces.")
    isolate_focus_in_3d: BoolProperty(name="Focus", default=False)

    max_pick_distance: IntProperty(name="Max Pick Distance", default=75, min=15, soft_max=100, subtype="PIXEL",
                                   description="Pick Distance for Pick Select, Quick Snap operators"
                                   )

    excluded_operators_for_overlay: CollectionProperty(name="Excluder Operators for Overlay", type=ExcludedOperator)
    ot: PointerProperty(name="Operators Settings", type=UNIV_OperatorsSettings)


    @property
    def glob_size(self) -> tuple[int, int]:
        return int(prefs().size_x), int(prefs().size_y)

    @property
    def texel_density(self):
        return utils.unit_conversion(self.texel, "m", self.texel_unit)

    @texel_density.setter
    def texel_density(self, td):
        self.texel = utils.unit_conversion(td, self.texel_unit, "m")

    def draw(self, context):
        layout = self.layout
        row = layout.row()
        row.prop(self, "tab", expand=True)

        if self.tab == "GENERAL":
            layout.prop(self, "debug")
            layout.prop(self, "mode")

            if "NOT_BL_EXT":
                import platform
                if platform.system() in ("Windows", "Linux"):

                    from .fastapi import clib
                    failed_ver = clib.FastAPI.failed_version
                    if failed_ver != -1:
                        if failed_ver > clib.EXPECTED_FASTAPI_VERSION:
                            text="You installed an OLD version of the library"
                        else:
                            text = "You installed a version of the library that is too NEW"
                        layout.label(text=f"{text} - {failed_ver}, expected - {clib.EXPECTED_FASTAPI_VERSION}.", icon="ERROR")

                    split = layout.split(factor=0.33)
                    split.prop(self, "use_fastapi")

                    split_sub = split.split(factor=0.5)
                    row = split_sub.row()
                    row.enabled = getattr(bpy.app, "online_access", True)
                    row.operator("wm.url_open", text="Open Download Link...").url = r"https://github.com/Oxicid/UniV/releases"

                    row = split_sub.row()
                    row.operator("wm.univ_check_lib")
            # TODO: Add link

            # layout.separator(factor=0.5)
            col = layout.column(align=True)
            col.prop(self, "use_texel", text="Use Texel in operators")
            col.prop(self, "use_csa_mods")
            col.prop(self, "split_toggle_uv_by_cursor")
            # layout.separator(factor=0.5)
            layout.prop(self, "show_split_toggle_uv_button")

            layout.label(text="QuickSnap:")
            layout.prop(self, "snap_points_default")
            layout.separator()

            layout.prop(self, "max_pick_distance")

        elif self.tab == "UI":
            box = layout.box()
            box.prop(self, "color_mode")

            split = box.split()
            col = split.column()

            if self.color_mode == "MONO":
                col.label(text="Green Color:")
                col.label(text="Gray Color:")
            else:
                col.label(text="Violet Color:")
                col.label(text="Cian Color:")
                col.label(text="Purple Color:")
                col.label(text="Pink Color:")

            col.label(text="White Color:")
            col.label(text="Select Arrow Color:")
            col = split.column()
            if self.color_mode == "MONO":
                col.prop(self, "icon_mono_green", text="")
                col.prop(self, "icon_mono_gray", text="")
            else:
                col.prop(self, "icon_colored_violet", text="")
                col.prop(self, "icon_colored_cian", text="")
                col.prop(self, "icon_colored_purple", text="")
                col.prop(self, "icon_colored_pink", text="")

            col.prop(self, "icon_common_white", text="")
            col.prop(self, "icon_common_select_arrow", text="")


            box_split = box.split(factor=0.25)
            box_split.prop(self, "icon_scale", text="Scale")

            box_split_sub = box_split.split(factor=0.75)
            row = box_split_sub.row(heading="Resolution:")
            row.prop(self, "icon_size", text="")
            box_split_sub.prop(self, "icon_antialiasing", text="AA")


            box_row = box.row(align=True)
            box_row.operator("wm.univ_icons_generator", text="Generate").generate_only_ws_tool_icon = False
            box_row.operator("wm.univ_icons_generator",
                               text="Generate only Workspace Tool icon").generate_only_ws_tool_icon = True

            # ========================================

            split = layout.split(factor=0.5)
            split.prop(self, "show_view_3d_panel")
            row = split.row(heading="3D Panel Category:")
            row.prop(self, "panel_3d_view_category", text="")

            layout.prop(self, "show_split_toggle_uv_button")

            from . import ui
            ui.UNIV_PT_GlobalSettings.draw_ui_settings(layout)

            if self.excluded_operators_for_overlay:
                box = layout.box()
                box.label(text="Excluded Operators for Overlay")
                col = box.column(align=True)
                for prop in self.excluded_operators_for_overlay:
                    row = col.row(align=True)
                    row.label(text=prop.idname)
                    ot = row.operator("scene.univ_excluded_operators_for_overlay_processing", text="", icon="PANEL_CLOSE")
                    ot.operation_type = "REMOVE"
                    ot.idname = prop.idname

        elif self.tab == "KEYMAPS":
            from .ui import draw_panel
            if "NOT_BL_EXT":
                row = layout.row()
                row.operator("wm.univ_keymaps_config", text="Restore").mode = "RESTORE"
                row.operator("wm.univ_keymaps_config", text="Off/On").mode = "TOGGLE"
                row.operator("wm.univ_keymaps_config", text="Delete User").mode = "DELETE_USER"
                row.operator("wm.univ_keymaps_config", text="Resolve Conflicts").mode = "RESOLVE_ALL"

            col = layout.column(align=True)

            split = col.split(factor=0.25, align=True)
            split.prop(self, "km_show_only_error", toggle=True)

            sub_row = split.row(align=True)
            if bpy.app.version >= (4, 1, 0):
                sub_row.prop(self, "km_name_filter", text="", icon="SORTALPHA", placeholder="Search by Name")
                sub_row.prop(self, "km_key_filter", text="", icon="KEYINGSET", placeholder="Search by Key-Binding")
            else:
                sub_row.prop(self, "km_name_filter", text="", icon="SORTALPHA")
                sub_row.prop(self, "km_key_filter", text="", icon="KEYINGSET")

            # Draw Keymaps
            it = keymaps.KeymapFilter.get_conflict_filtered_keymaps(keymaps.keys_areas)
            for area, kc, km, filtered_keymaps in it:
                panel = draw_panel(layout, area)
                if panel:
                    col = panel.column(align=True)

                    sorted_keymaps = keymaps.KeymapFilter.get_sorted(km, filtered_keymaps, self.km_show_only_error)

                    # layout.context_pointer_set("keymap", km)  # Need for avoid poll in restore/remove keymap.

                    for config_filtered in sorted_keymaps:
                        box = col.box()
                        box.context_pointer_set("keymap", km)  # Need for avoid poll in restore/remove keymap.
                        for univ_kmi in config_filtered.univ_keys:
                            rna_keymap_ui.draw_kmi([], kc, km, univ_kmi, box, 0)
                            # Skip showing errors when univ keymap disabled.
                            if univ_kmi.active:
                                self.draw_conflict_keymaps(box, config_filtered, kc)
                                box.context_pointer_set("keymap", km)


            # Workspace Tool.
            it = keymaps.KeymapFilter.get_conflict_filtered_keymaps(keymaps.keys_areas_workspace, is_ws=True)
            for area, kc, km, filtered_keymaps in it:
                subpanel = draw_panel(layout, "Workspace Tool: " + area)
                if subpanel:
                    col = subpanel.column(align=True)

                    sorted_keymaps = keymaps.KeymapFilter.get_sorted(km, filtered_keymaps, self.km_show_only_error, ws_ignore_kmi="view3d.select_box")
                    for config_filtered in sorted_keymaps:
                        box = col.box()
                        box.context_pointer_set("keymap", km)  # Need for avoid poll in restore/remove keymap.
                        for univ_kmi in config_filtered.univ_keys:
                            rna_keymap_ui.draw_kmi([], kc, km, univ_kmi, box, 0)
                            if univ_kmi.active:
                                self.draw_conflict_keymaps(box, config_filtered, kc)
                                box.context_pointer_set("keymap", km)

            layout.label(
                text="To restore deleted keymaps, just reload the addon. But it is better to use the checkboxes to disable them",
                icon="INFO")

        # elif self.tab == "INFO":
        else:
            enable = True
            if hasattr(bpy.app, "online_access"):
                enable = bpy.app.online_access
            row = layout.row(align=True)
            row.enabled = enable
            row.operator("wm.url_open", text="GitHub").url = r"https://github.com/Oxicid/UniV"

            if "NOT_BL_EXT":
                row.operator("wm.url_open", text="YouTube").url = r"https://www.youtube.com/@oxicid6058"
                row.operator("wm.url_open", text="Discord").url = r"https://discord.gg/SAvEbGTkjR"
                row.operator("wm.url_open", text="Blender Market").url = r"https://blendermarket.com/products/univ?search_id=32308413"

                from .icons import icons
                if univ_pro:
                    layout.label(text="You are using the Pro version", icon="FAKE_USER_ON")
                else:
                    layout.label(text="You are using the Lite version", icon="FAKE_USER_OFF")

                layout.label(text="UniV Pro includes such advanced operators and features as:")
                row = layout.row(align=True)
                row.label(text="", icon_value=icons.horizontal_c)
                row.label(text="Constraints System - straightening along supporting edge loops.", icon_value=icons.vertical_b)

                row = layout.row(align=True)
                row.label(text="", icon_value=icons.x)
                row.label(text="Unwrap Along Axis.", icon_value=icons.y)
                layout.label(text="Trim System.", icon="MOD_MULTIRES")
                layout.label(text="More Checker Textures like: Gravity, Atlux, Simple.", icon_value=icons.checker)
                layout.label(text="Real-time seam display.", icon_value=icons.cut)
                layout.label(text="Real-time display of selected geometry in non-sync mode.", icon_value=icons.arrow)
                layout.label(text="Rectify - straightens the island by selected 4 boundary vertices, works also with triangles and N-Gon too.",
                             icon_value=icons.rectify)
                layout.separator(factor=0.35)
                layout.label(text="Transfer - interactively transfers a UV layer from one object to another.",
                             icon_value=icons.transfer)
                layout.separator(factor=0.35)
                layout.label(text="Select by Flat [2D and 3D] - select linked flat faces by angle", icon_value=icons.flat)
                layout.separator(factor=0.35)
                layout.label(text="Loop Select [2D and 3D] [Ctrl+Alt+WheelUp] - edge loop select, works also with triangles and N-Gon too.",
                             icon_value=icons.loop_select)
                layout.separator(factor=0.35)
                layout.label(text="Drag [Alt + Drag LMB] - this operator is similar to the QuickSnap operator, but has fundamental differences:",
                             icon_value=icons.fill)
                layout.label(text="     1) It works only with islands")
                layout.label(text="     2) Moves only one island")
                layout.label(text="     3) Unselects all other elements and selects the picked island.")
                layout.label(
                    text="     4) Faster manipulation, LMB + Alt + Drag moves the islands, if you release LMB - the operator ends.")
                layout.label(text="     5) Can pull out overlapped flipped islands.")
                layout.label(text="     6) Snapping is not a key and intrusive feature.")
                layout.separator(factor=0.35)
                layout.label(text="Stack - has more advanced options such as working with symmetrical UV islands as well as working with Mesh islands ",
                             icon_value=icons.stack)
                layout.label(
                    text="Select Similar - Selects similar islands, useful in combination with the Stack operator ", icon_value=icons.arrow)
                layout.label(
                    text="Box Projection Pro- Has an Orient 3D option, which tightly projects cube-shaped elements ", icon_value=icons.box)

            import textwrap
            light_docs_info = textwrap.dedent("""
            Many operators support the Pick system. 
            This means that when an operation is triggered via a keymap with no mesh elements selected, it is applied to the nearest vert & edge & island. This greatly improves convenience, letting you avoid the effects Sync (select) mode has on shared edges and vertices.
            
            There is much more to UniV operators than you might think at first glance. Many operators are context-dependent, for example, on Sync state, selection mode (Verts, Edge, Face and Islands), as well as on pressed Ctrl, Shift, Alt (CSA) keys and combinations thereof.
            
            That is, before pressing the LMB button press CSA, then other modes of the operator are called. And these modifications are subject to a certain logic, which in most cases works:
            
            Ctrl - To Cursor for transform or Deselect for select
            Alt - Alternative operation that is fundamentally different from the default.
            Shift - Individual, Inplace for transform or Extend for select
            
            But you don't have to use the CSA keys, because a panel appears in the lower left corner where you can change the properties
            
            
            Also, the addon doesn't impose its hotkeys on you, but you can easily enable them in Edit->Preferences->Extensions->UniV->Keymaps. But some operators due to their specificity can be called only through keymaps (QuickSnap, SplitUVToggle, SyncUVToggle).
            """)

            width = 80
            for r in context.area.regions:
                if r.type == "WINDOW":
                    width = r.width // 6
                    break
            width = width * (1 / context.preferences.view.ui_scale) - 2

            box = layout.box()
            for paragraph in light_docs_info.strip().splitlines():
                if paragraph.strip():
                    for line in textwrap.fill(paragraph, width=width).splitlines():
                        box.label(text=line)
                else:
                    box.separator()


    @staticmethod
    def draw_conflict_keymaps(box, config_filtered, kc):
        for (default_km, default_kmi) in config_filtered.conflict_keys:
            box_split = box.split(align=True, factor=0.5)
            box_split.label(text=" ", icon="ERROR" if default_kmi.active else "BLANK1")
            box.context_pointer_set("keymap", default_km)
            rna_keymap_ui.draw_kmi([], kc, default_km, default_kmi, box_split, 0)

    def get_active_trim_slot(self) -> "UNIV_TrimPresetsSlot":
        try:
            return self.trims_presets_slots[self.active_trim_slot_index]
        except:  # noqa
            # Index Error case, get last preset.
            if self.trims_presets_slots:
                return self.trims_presets_slots[-1]
            else:
                # Empty collection case, avoid None, for avoid checks.
                print("UniV: Trims: Auto added active trim index")  # TODO: Disable this
                return self.trims_presets_slots.add()

# fmt: on


class UNIV_OT_ShowAddonPreferences(bpy.types.Operator):
    bl_idname = "wm.univ_show_addon_preferences"
    bl_label = "Addon Preferences"

    def execute(self, context):
        bpy.ops.screen.userpref_show()
        context.preferences.active_section = "ADDONS"
        context.window_manager.addon_search = "UniV"
        return {"FINISHED"}
