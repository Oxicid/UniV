# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


import typing  # noqa

import numpy as np  # noqa
from math import pi

from .bench import timer, profile
from .draw import *
from . import gn
from .other import *
from .shapes import *
from .ubm import *
from .bm_select import *
from .bm_tag import *
from .bm_iterable import *
from .bm_walk import *
from .umath import *
from . import uv_parametrizer
from .. import utypes

import mathutils
from mathutils import Vector, Matrix

resolutions = (
    ("128", "128", ""),
    ("256", "256", ""),
    ("512", "512", ""),
    ("1024", "1024", ""),
    ("2048", "2048", ""),
    ("4096", "4096", ""),
    ("8192", "8192", ""),
)
resolution_name_to_value = {
    "128": 128,
    "256": 256,
    "512": 512,
    "1K": 1024,
    "2K": 2048,
    "4K": 4096,
    "8K": 8192,
}
resolution_value_to_name = {
    128: "128",
    256: "256",
    512: "512",
    1024: "1K",
    2048: "2K",
    4096: "4K",
    8192: "8K",
}

univ_root_path = __package__.rsplit(".", 1)[0]

if bpy.app.version >= (4, 2, 0):
    extension_path_user = bpy.utils.extension_path_user
else:

    def extension_path_user(package, *, path="", create=False):
        import os
        import _bpy  # noqa

        if bpy.app.version >= (4, 2, 0):
            from addon_utils import _extension_module_name_decompose  # noqa

            # Handles own errors.
            repo_module, pkg_idname = _extension_module_name_decompose(package)
        else:
            repo_module = "UniV"
            pkg_idname = ""

        target_path = _bpy.user_resource("DATAFILES")
        # Should always be true.
        if target_path:
            if bpy.app.version >= (4, 0, 0):
                if path:
                    target_path = os.path.join(target_path, ".user", repo_module, pkg_idname, path)
                else:
                    target_path = os.path.join(target_path, ".user", repo_module, pkg_idname)
            else:
                if path:
                    target_path = os.path.join(target_path, ".user", repo_module, path)
                else:
                    target_path = os.path.join(target_path, ".user", repo_module)
            if create:
                # create path if not existing.
                if not os.path.exists(target_path):
                    try:
                        os.makedirs(target_path)
                    except Exception:  # noqa
                        import traceback

                        traceback.print_exc()
                        target_path = ""
                elif not os.path.isdir(target_path):
                    print("Path {!r} found but isn't a directory!".format(target_path))
                    target_path = ""

        return target_path


def glob_resolutions_to_name():
    from ..preferences import prefs

    xsize = int(prefs().size_x)
    ysize = int(prefs().size_y)

    x_size_name = resolution_value_to_name[xsize]
    y_size_name = resolution_value_to_name[ysize]
    return f"{x_size_name}x{y_size_name}" if xsize != ysize else x_size_name


def resolutions_to_name(xsize, ysize):
    x_size_name = resolution_value_to_name[xsize]
    y_size_name = resolution_value_to_name[ysize]
    return f"{x_size_name}x{y_size_name}" if xsize != ysize else x_size_name


class NoInit:
    def __getattribute__(self, item):
        raise AttributeError(f"Object not initialized")

    def __bool__(self):
        raise AttributeError(f"Object not initialized")

    def __len__(self):
        raise AttributeError(f"Object not initialized")


# noinspection PyTypeHints
class OverlapHelper:
    lock_overlap: bpy.props.BoolProperty(name="Lock Overlaps", default=False)
    lock_overlap_mode: bpy.props.EnumProperty(
        name="Lock Overlaps Mode", default="ANY", items=(("ANY", "Any", ""), ("EXACT", "Exact", ""))
    )
    threshold: bpy.props.FloatProperty(
        name="Distance", default=0.001, min=0.0, soft_min=0.00005, soft_max=0.00999
    )

    def draw_overlap(self, toggle=True):
        layout = self.layout  # noqa
        if self.lock_overlap:
            if self.lock_overlap_mode == "EXACT":
                layout.prop(self, "threshold", slider=True)
            layout.row().prop(self, "lock_overlap_mode", expand=True)
        layout.prop(self, "lock_overlap", toggle=toggle)

    def calc_overlapped_island_groups(self, all_islands):
        assert self.lock_overlap, "Enable Lock Overlap option"
        threshold = None if self.lock_overlap_mode == "ANY" else self.threshold
        return utypes.UnionIslands.calc_overlapped_island_groups(all_islands, threshold)


class PaddingHelper:
    # noinspection PyTypeHints
    padding_multiplayer: bpy.props.FloatProperty(
        name="Padding Multiplayer", default=1, min=-32, soft_min=0, soft_max=4, max=32
    )

    def __init__(self):
        self.padding = 0.0

    def draw_padding(self):
        layout = self.layout  # noqa
        if self.padding_multiplayer:
            from .. import preferences

            pref = preferences.prefs()
            layout.separator(factor=0.35)
            layout.label(text=f"Global Texture Size = {min(int(pref.size_x), int(pref.size_y))}")
            layout.label(
                text=f"Padding = {pref.padding}({int(pref.padding * self.padding_multiplayer)})px"
            )

        layout.prop(self, "padding_multiplayer", slider=True)

    def calc_padding(self):
        from .. import preferences

        pref = preferences.prefs()
        self.padding = int(pref.padding * self.padding_multiplayer) / min(
            int(pref.size_x), int(pref.size_y)
        )

    def report_padding(self):
        if self.padding:
            img_size = get_active_image_size()
            if img_size:  # TODO: Get active image size from material id
                from .. import preferences

                pref = preferences.prefs()
                if min(int(pref.size_x), int(pref.size_y)) != min(img_size):
                    self.report(  # noqa
                        {"WARNING"},
                        "Global and Active texture sizes have different values, "
                        "which will result in incorrect padding.",
                    )

    @staticmethod
    def get_padding_multiplayer_from_aspect_by_axis(aspect, is_horizontal):
        if is_horizontal:
            return max(1.0, 1.0 / aspect)
        else:
            return max(1.0, aspect)


class ViewBoxSyncBlock:
    def __init__(self, bbox):
        from ..utypes import BBox

        self.view_box: BBox = bbox
        self.has_blocked = False
        self.skip = True

    @classmethod
    def from_area(cls, area):
        if area and area.ui_type == "UV" and not USE_GENERIC_UV_SYNC:
            reg = area.regions[-1]
            if reg.type == "WINDOW":
                from ..utypes import BBox

                n_panel_width = next(r.width for r in area.regions if r.type == "UI")
                tools_width = next(r.width for r in area.regions if r.type == "TOOLS")

                min_v = Vector(reg.view2d.region_to_view(tools_width, 0))
                max_v = Vector(reg.view2d.region_to_view(reg.width - n_panel_width, reg.height))

                view_rect = BBox.init_from_minmax(min_v, max_v)
                view_rect.scale(0.6)
                return cls(view_rect)

        view_box = cls(None)
        view_box.skip = True
        return view_box

    def draw_if_blocked(self):
        if self.has_blocked:
            update_area_by_type("IMAGE_EDITOR")
            from ..draw import LinesDrawSimple

            LinesDrawSimple.draw_register(self.view_box.draw_data_lines(), (0.1, 1, 1, 0.5))

    def skip_from_param(self, umesh: "utypes.UMesh", select: bool):
        self.skip = True
        if not USE_GENERIC_UV_SYNC:
            if select and umesh.sync:
                if self.view_box and umesh.is_edit_bm:
                    if umesh.elem_mode != "FACE":
                        if not umesh.has_full_selected_uv_faces():
                            self.skip = False

    def filter_by_isect_islands(self, islands):
        if not self.skip:
            islands.islands = [isl for isl in islands if self.isect_island(isl)]

    @staticmethod
    def _isl_has_inner_elem(island: "utypes.AdvIsland"):
        uv = island.umesh.uv

        if island.umesh.elem_mode == "VERT":
            for crn in island.corners_iter():
                if not crn.vert.select:
                    continue
                uv_co = crn[uv].uv
                for l_crn in crn.vert.link_loops:
                    if l_crn.face.hide:
                        continue
                    if l_crn[uv].uv != uv_co:
                        break
                else:
                    return True
            return None
        else:
            for crn in island.corners_iter():
                if not crn.edge.select:
                    continue
                pair = crn.link_loop_radial_prev
                if pair == crn or pair.face.hide:
                    # If there is no pair crn, or it is hidden, then this edge is chosen deliberately.
                    return True

                if (
                    crn.link_loop_next[uv].uv == pair[uv].uv
                    or crn[uv].uv == pair.link_loop_next[uv].uv
                ):
                    return True
            return None

    def isect_island(self, island):
        """NOTE: For the intersection check (isect) to work correctly,
        all islands must be sorted by their intersection data first, before applying any transformations.
        """
        from ..utypes import BBox, AdvIsland

        if self.skip:
            return True

        view: BBox = self.view_box
        if not island.is_full_face_selected():
            selected_faces = [f for f in island if f.select]
            island = AdvIsland(selected_faces, island.umesh)

        isl_bbox: BBox = island.calc_bbox()

        if not view.isect(isl_bbox):
            if self._isl_has_inner_elem(island):
                return True

            self.has_blocked = True
            return False

        if view.isect_island(island):
            island.bvh = None
            return True
        island.bvh = None

        if self._isl_has_inner_elem(island):
            return True
        self.has_blocked = True
        return False

    @staticmethod
    def _segment_has_inner_elem(seg: "utypes.Segment"):
        uv = seg.umesh.uv
        if any(adv_crn.is_pair for adv_crn in seg):
            return True

        if seg.umesh.elem_mode == "VERT":
            for crn in seg:
                assert crn.vert.select
                uv_co = crn[uv].uv
                for l_crn in crn.vert.link_loops:
                    if l_crn.face.hide:
                        continue
                    if l_crn[uv].uv != uv_co:
                        break
                else:
                    return True

        return False

    # TODO: Test view_box on old versions (Individual Align OT)
    def isect_segment(self, seg):
        # TODO: Skip blocking when segment one.
        from ..utypes import BBox

        if self.skip:
            return True

        view: BBox = self.view_box
        seg_bbox: BBox = seg.calc_bbox()

        if not view.isect(seg_bbox):
            if self._segment_has_inner_elem(seg):
                return True
            self.has_blocked = True
            return False
        elif view.is_isect_by_inbetween_axis(seg_bbox):
            return True

        if self._segment_has_inner_elem(seg):
            return True

        # TODO: Add checking by containing in view box.
        self.has_blocked = True
        return False

    def has_inner_selection(self, island):
        if self.skip:
            return True
        if not (island.umesh.elem_mode != "FACE"):
            return True

        assert island.umesh.sync

        uv = island.umesh.uv
        if island.umesh.elem_mode == "VERT":

            def vert_has_unpair_select(crn_: BMLoop):
                if not crn_.vert.select:
                    return False
                # If the number of all visible faces and the number of linked corners are the same,
                # then they belong to the same island, and this is not a random selection.
                count_visible_faces = sum(not f_.hide for f_ in crn_.vert.link_faces)
                count_linked_corners = len(get_linked(crn_)) + 1
                return count_visible_faces == count_linked_corners

            get_linked = get_linked_crn_fn(island.umesh)  # TODO: Replace with simple linked check (without pair)
            for f in island:
                for crn in f.loops:
                    if vert_has_unpair_select(crn):
                        return True
        else:

            def edge_has_unpair_select(crn_: BMLoop):
                if not crn_.edge.select:
                    return False
                if crn_.edge.is_boundary:
                    return True
                if crn_.edge.seam:
                    return False
                pair = crn_.link_loop_radial_prev
                if pair.face.hide:
                    return True
                return is_pair(crn_, pair, uv)

            for f in island:
                for crn in f.loops:
                    if edge_has_unpair_select(crn):
                        return True
        return False

    def filter_verts(self, corners, umesh):
        if self.skip:
            return corners

        get_linked_it_inc = get_linked_crn_iter_fn(umesh, included=True, with_seam=False)
        uv = umesh.uv
        xmin = self.view_box.xmin
        xmax = self.view_box.xmax
        ymin = self.view_box.ymin
        ymax = self.view_box.ymax

        filtered_corners = set()
        for crn in corners:
            if crn in filtered_corners:
                continue

            x, y = crn[uv].uv
            if xmin <= x <= xmax and ymin <= y <= ymax:
                filtered_corners.update(get_linked_it_inc(crn))
                continue

            # Add outside unpair vertices
            linked = []
            uv_co = crn[uv].uv
            for l_crn in crn.vert.link_loops:
                if l_crn.face.hide:
                    continue
                if uv_co != l_crn[uv].uv:
                    break
                linked.append(crn)
            else:
                filtered_corners.update(linked)

        assert len(filtered_corners) <= len(corners)
        if len(filtered_corners) < len(corners):
            self.has_blocked = True
        return filtered_corners

    def filter_edges(self, corners: list[BMLoop], umesh):
        if self.skip:
            return corners

        uv = umesh.uv
        xmin = self.view_box.xmin
        xmax = self.view_box.xmax
        ymin = self.view_box.ymin
        ymax = self.view_box.ymax
        l1_a, l1_b, l2_a, l2_b, l3_a, l3_b, l4_a, l4_b = self.view_box.draw_data_lines()
        from mathutils.geometry import intersect_line_line_2d

        is_invisible = is_invisible_func(umesh)
        is_boundary = is_boundary_func(umesh, with_seam=False)
        filtered_corners = set()
        for crn in corners:
            if crn in filtered_corners:
                continue

            if not is_boundary(crn):
                filtered_corners.add(crn)
                filtered_corners.add(crn.link_loop_radial_prev)
                continue
            elif crn.edge.is_boundary or is_invisible(crn.link_loop_radial_prev.face):
                filtered_corners.add(crn)
                continue

            pt_1 = crn[uv].uv
            pt_2 = crn.link_loop_next[uv].uv
            if (
                xmin <= pt_1.x <= xmax and ymin <= pt_1.y <= ymax
                or xmin <= pt_2.x <= xmax and ymin <= pt_2.y <= ymax
            ):  # fmt: skip
                filtered_corners.add(crn)
                continue

            if (
                intersect_line_line_2d(pt_1, pt_2, l1_a, l1_b)
                or intersect_line_line_2d(pt_1, pt_2, l2_a, l2_b)
                or intersect_line_line_2d(pt_1, pt_2, l3_a, l3_b)
                or intersect_line_line_2d(pt_1, pt_2, l4_a, l4_b)
            ):
                filtered_corners.add(crn)

        assert len(filtered_corners) <= len(corners)
        if len(filtered_corners) < len(corners):
            self.has_blocked = True
        return filtered_corners

    def flush_if_blocked(self):
        if self.has_blocked:
            from ..draw import LinesDrawSimple

            LinesDrawSimple.draw_register(self.view_box.draw_data_lines(), (0.05, 0.2, 0.9, 0.1))

    def __str__(self):
        return f"View Box={self.view_box}, Skip={self.skip}, Has Blocked={self.has_blocked}"


class SVG:

    def __init__(self, filepath):
        """
        Load specified SVG file
        """
        import xml.dom.minidom
        from mathutils import Matrix

        try:
            from io_curve_svg import import_svg  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "UniV: Failed to generate icons, possibly the svg module was rewritten in C++"
            )

        # import os
        # svg_name = os.path.basename(filepath)

        node = xml.dom.minidom.parse(filepath)

        m = Matrix()
        m = m @ Matrix.Scale(1.0 / 90.0 * 0.3048 / 12.0, 4, Vector((1.0, 0.0, 0.0)))
        m = m @ Matrix.Scale(-1.0 / 90.0 * 0.3048 / 12.0, 4, Vector((0.0, 1.0, 0.0)))

        rect = (0, 0)

        self._context = {
            "defines": {},
            "rects": [rect],
            "rect": rect,
            "matrix_stack": [],
            "matrix": m,
            "materials": {},
            "styles": [None],
            "style": None,
            "do_colormanage": False,
        }

        self.loader = import_svg.SVGGeometryContainer(node, self._context)
        self.loader.parse()

    @classmethod
    def load(cls, filepath, report=None):
        import xml

        # error in code should raise exceptions but loading
        # non SVG files can give useful messages.
        try:
            return cls(filepath)
        except (xml.parsers.expat.ExpatError, UnicodeEncodeError) as e:
            import traceback

            traceback.print_exc()
            error_message = (
                f"UniV: Unable to parse XML, {type(e).__name__}:{e} for file {filepath!r}"
            )
            if report:
                report({"ERROR"}, error_message)
            else:
                print(error_message)
            return None

    @staticmethod
    def get_size(filepath: str):
        import xml
        from xml.etree import ElementTree

        try:
            tree = ElementTree.parse(filepath)
            firs_line = tree.getroot()

            w = firs_line.get("width", "2048").replace("pt", "")
            h = firs_line.get("height", "2048").replace("pt", "")
            return int(w), int(h)

        except (xml.parsers.expat.ExpatError, UnicodeEncodeError):
            import traceback

            traceback.print_exc()

            # TODO: Fill to 0..1 box by general boundary box and try get by view box
            print(f"UniV: SVG: Unable to retrieve texture size, so default values are used. ")
            return 2048, 2048

    @staticmethod
    def get_view_box(filepath: str):
        import xml
        from xml.etree import ElementTree

        try:
            tree = ElementTree.parse(filepath)
            firs_line = tree.getroot()

            view_box = firs_line.get("viewBox", "0 0 32 32")
            xmin, ymin, xmax, ymax = view_box.split()

            return utypes.BBox(float(xmin), float(xmax), float(ymin), float(ymax))

        except (xml.parsers.expat.ExpatError, UnicodeEncodeError):
            import traceback

            traceback.print_exc()

            print(f"UniV: SVG: Unable to retrieve view box, so default values are used. ")
            return utypes.BBox(0.0, 32.0, 0.0, 32.0)

    def to_bboxes(self) -> "list[tuple[utypes.BBox, Vector]]":
        bboxes_with_color_and_mtx = []
        for curv in self.loader._geometries:  # noqa # pylint: disable=W0212
            for geo in curv._geometries:  # noqa # pylint: disable=W0212
                self._geom_to_box(geo, bboxes_with_color_and_mtx)

        return bboxes_with_color_and_mtx

    @classmethod
    def _geom_to_box(cls, geo, bboxes_with_color_and_mtx):
        from io_curve_svg import import_svg

        if type(geo) == import_svg.SVGGeometryG:
            for g in geo._geometries:  # noqa # pylint: disable=W0212
                cls._geom_to_box(g, bboxes_with_color_and_mtx)
            return

        elif type(geo) == import_svg.SVGGeometryRECT:
            x, y, w, h = [
                float(rect_data) for rect_data in geo._rect  # noqa # pylint: disable=W0212
            ]
            bb = utypes.BBox(x, x + w, y, y + h)
        elif type(geo) == import_svg.SVGGeometryPATH:
            bb = utypes.BBox()
            for spline in geo._splines:  # noqa # pylint: disable=W0212
                for pt in spline["points"]:
                    xy = pt["x"], pt["y"]
                    bb.add(xy)
        elif type(geo) in (import_svg.SVGGeometryCIRCLE, import_svg.SVGGeometryELLIPSE):
            cx = float(geo._cx)  # noqa # pylint: disable=W0212
            rx = float(geo._rx)  # noqa # pylint: disable=W0212

            cy = float(geo._cy)  # noqa # pylint: disable=W0212
            ry = float(geo._ry)  # noqa # pylint: disable=W0212

            bb = utypes.BBox(cx - rx, cx + rx, cy - ry, cy + ry)
        else:
            print(f"UniV: Type {type(geo)} not support for creating trim")
            return

        mtx = geo.getTransformMatrix()
        if not mtx:
            mtx = Matrix.Identity(4)
        color = Vector((1, 1, 1, 0))
        mtl = geo._styles.get("fill")  # noqa # pylint: disable=W0212
        if mtl:
            color = Vector(mtl.diffuse_color)

        # TODO: Apply matrix before convert to box
        min3d = mtx @ bb.min.to_4d()
        max3d = mtx @ bb.max.to_4d()
        bb = utypes.BBox.calc_bbox((min3d.xy, max3d.xy))
        bboxes_with_color_and_mtx.append((bb, color))


class KDTree:  # For 2D.
    def __init__(self, size):
        self.kdtree2d = mathutils.kdtree.KDTree(size)

    def find(self, co) -> tuple[Vector, int, float] | tuple[None, None, None]:
        res = self.kdtree2d.find(co.to_3d())
        find_co = res[0]
        if find_co:
            return find_co.to_2d(), res[1], res[2]
        return res

    def find_range(self, co: Vector, radius: float) -> list[tuple[Vector, int, float]]:
        return [(res[0].to_2d(), res[1], res[2]) for res in self.kdtree2d.find_range(co.to_3d(), radius)]


    def find_n(self, co: Vector, n: int) -> list[tuple[Vector, int, float]]:
        return [(res[0].to_2d(), res[1], res[2]) for res in self.kdtree2d.find_n(co.to_3d(), n)]



def KDTree_from_coords(coords: typing.Sequence[Vector], dimensions: int=3) -> mathutils.kdtree.KDTree:

    if dimensions == 3:
        kdtree = mathutils.kdtree.KDTree(len(coords))
    elif bpy.app.version >= (5, 3, 0):
        kdtree = mathutils.kdtree.KDTree(len(coords), dimensions=dimensions)  # noqa
    else:
        assert dimensions == 2
        u_kdtree = KDTree(len(coords))
        kdtree = u_kdtree.kdtree2d

        kdtree_insert = kdtree.insert
        for i, co in enumerate(coords):
            kdtree_insert(co.to_3d(), i)
        kdtree.balance()
        return u_kdtree

    kdtree_insert = kdtree.insert
    for i, co in enumerate(coords):
        kdtree_insert(co, i)
    kdtree.balance()
    return kdtree


class BVHTree2D:
    def __init__(self, tree_flat, tree_extruded, points):
        self.tree_flat: mathutils.bvhtree.BVHTree = tree_flat
        self.tree_extruded: mathutils.bvhtree.BVHTree = tree_extruded
        self.points_for_raycast = points

    @classmethod
    def from_adv_island(cls, isl):
        idx = 0
        idx_ext = 0
        uv = isl.umesh.uv

        coords: list[Vector] = []
        coords_ext: list[Vector] = []
        all_indices: list[list[int]] = []
        all_indices_ext: list[list[int]] = []

        visited_edges = set()  # For remove duplicates.

        for f in isl.faces:
            indices = []
            indices_ext = []
            for crn in f.loops:
                uv_co = crn[uv].uv.copy().freeze()
                co = uv_co.to_3d()

                coords.append(co)
                indices.append(idx)
                idx += 1

                uv_co_next = crn.link_loop_next[uv].uv.copy().freeze()

                edge = (uv_co, uv_co_next)
                if edge not in visited_edges:
                    # Tris from border.
                    visited_edges.add(edge)
                    visited_edges.add((uv_co_next, uv_co))

                    coords_ext.append(co)
                    indices_ext.append(idx_ext)
                    idx_ext += 1

                    co_next_a = uv_co_next.to_3d()
                    co_next_a.z = 1.0
                    coords_ext.append(co_next_a)
                    indices_ext.append(idx_ext)
                    idx_ext += 1

                    co_next_b = uv_co_next.to_3d()
                    co_next_b.z = -1.0
                    coords_ext.append(co_next_b)
                    indices_ext.append(idx_ext)
                    idx_ext += 1

                all_indices.append(indices)
                all_indices_ext.append(indices_ext)

        flat = mathutils.bvhtree.BVHTree.FromPolygons(coords, all_indices)
        extruded = mathutils.bvhtree.BVHTree.FromPolygons(coords_ext, all_indices_ext)

        points = []
        step = max(len(isl) // 4, 1)
        for i in range(0, len(isl), step):
            f = isl[i]
            co = face_centroid_uv(f, uv).to_3d()
            co.z = 0.5
            points.append(co)

        return cls(flat, extruded, points)

    @classmethod
    def from_bbox(cls, bbox):
        coords: list[Vector] = []
        coords_ext: list[Vector] = []
        for line_a, line_b in splitshift_fast(bbox.draw_data_verts()):
            line_a = line_a.to_3d()
            line_b = line_b.to_3d()

            coords.append(line_a)
            coords_ext.append(line_a)

            co_next_a = line_b.copy()
            co_next_a.z = 1.0
            coords_ext.append(co_next_a)

            co_next_b = line_b.copy()
            co_next_b.z = -1.0
            coords_ext.append(co_next_b)

        flat = mathutils.bvhtree.BVHTree.FromPolygons(coords, [list(range(4))])
        extruded = mathutils.bvhtree.BVHTree.FromPolygons(coords_ext, [list(range(12))])

        points = []
        for v in bbox.draw_data_verts():
            v = v.to_3d()
            v.z = 0.5
            points.append(v)

        center = bbox.center.to_3d()
        center.z = 0.5
        points.append(center)

        return cls(flat, extruded, points)

    def is_overlap(self, other_tree: "BVHTree2D"):
        for co in self.points_for_raycast:
            if other_tree.tree_flat.ray_cast(co, [0.0, 0.0, -1.0])[0]:
                return True

        return bool(
                self.tree_flat.overlap(other_tree.tree_extruded)
                or
                self.tree_extruded.overlap(other_tree.tree_flat)
        )


store_for_avoid_gc: list[list[tuple[str, ...] | None]] = []


def ENUM(*items: str | None | tuple[str, ...] | tuple[tuple[str, str] | tuple[str, str, str]]):
    """Convert str and tuple to items for bpy.props.EnumProperty
    Examples:
        ENUM('WHITE', 'ORANGE')                                             # (('WHITE', 'White', 'White'), ('ORANGE', 'Orange', 'Orange'))
        ENUM('WHITE_COLOR', ...)                                            # (('WHITE', 'White Color', 'White Color'), ...)
        ENUM(('WHITE', 'White Color'), ...)                                 # (('WHITE', 'White Color', ''), ...)
        ENUM(('WHITE', 'White Color', ''), ...)                             # (('WHITE', 'White Color', ''), ...)
        ENUM(('WHITE', '', ''), ...)                                        # (('WHITE', '', ''), ...)

        ENUM(('WHITE', '', 'White Color'), ...)                             # (('WHITE', '', 'White Color'), ...)
        ENUM(('WHITE', '', '', 'EMPTY', 10), ...)                           # (('WHITE', '', '', 'EMPTY', 10), ...)
        ENUM(('WHITE', '', '', 'EMPTY'), ('ORANGE', '', '', 'HIDE_ON'))     # (('WHITE', '', '', 'EMPTY', 0), ('ORANGE', '', '', 'HIDE_ON', 1))

        # None used like separator
        ENUM('WHITE', None, ...)                                            # (('WHITE', 'White', 'White'), None, ...)
    """

    def idname_to_name(s) -> str:
        return " ".join(x.capitalize() for x in s.split("_"))

    ret_enum = []
    for i, v in enumerate(items):
        match v:
            case str():
                name = idname_to_name(v)
                ret_enum.append((v, name, name))

            case str(), str():
                idname, name = v
                assert (
                    name
                ), "UniV: Expected a non-empty name when two arguments are passed to EnumProperty"
                ret_enum.append((*v, ""))

            case str(), str(), str():
                idname, name, descr = v  # Default behavior.
                ret_enum.append((idname, name, descr))

            case str(), str(), str(), str():
                idname, name, descr, icon = v
                assert icon
                ret_enum.append((idname, name, descr, icon, str(i)))
            case None:
                ret_enum.append(None)  # Separator
            case _:
                raise NotImplementedError(
                    f"Type {type(v).__qualname__} not implement for enum, items: {v}"
                )

    global store_for_avoid_gc
    store_for_avoid_gc.append(ret_enum)
    return ret_enum


def get_pad():
    from .. import preferences

    pref = preferences.prefs()
    return int(pref.padding) / min(int(pref.size_x), int(pref.size_y))


def set_global_texel(isl: "utypes.AdvIsland", calc_bbox=True):
    from ..preferences import univ_settings

    if not univ_settings().use_texel:
        return False

    if isl.area_3d == -1.0:
        if isinstance(isl.umesh.value, Vector):
            isl.calc_area_3d(isl.umesh.value)
        else:
            isl.calc_area_3d()

    if isl.area_uv == -1.0:
        isl.calc_area_uv()

    if calc_bbox:
        isl.calc_bbox()

    # TODO: Double scale for small area island
    texture_size = (int(univ_settings().size_x) + int(univ_settings().size_y)) / 2
    res = isl.set_texel(univ_settings().texel_density, texture_size)
    return bool(res)


def get_scale_from_texel() -> float:
    from ..preferences import prefs

    if prefs().use_texel:
        size_x = int(prefs().size_x)
        size_y = int(prefs().size_y)
        target_texel = (size_x + size_y) / 2
        return prefs().texel_density / target_texel
    return 1.0


def sync():
    try:
        return bpy.context.scene.tool_settings.use_uv_select_sync
    except AttributeError:  # _RestrictContext.
        return True


def calc_avg_normal(umeshes):
    size = sum(len(umesh.bm.faces) for umesh in umeshes)

    normals = np.empty(3 * size).reshape((-1, 3))
    areas = np.empty(size)

    i = 0
    for umesh in umeshes:
        for f in umesh.bm.faces:
            normals[i] = f.normal.to_tuple()
            areas[i] = f.calc_area()
            i += 1

    weighted_normals = normals * areas[:, np.newaxis]
    summed_normals = np.sum(weighted_normals, axis=0)

    return summed_normals / np.linalg.norm(summed_normals)


def find_min_rotate_angle(angle):
    return -(round(angle / (pi / 2)) * (pi / 2) - angle)


def calc_convex_points(points_append):
    return [points_append[i] for i in mathutils.geometry.convex_hull_2d(points_append)]


def calc_min_align_angle(points, aspect=1.0):
    if aspect != 1.0:
        vec_aspect = Vector((aspect, 1.0))
        points = [pt * vec_aspect for pt in points]
    align_angle_pre = mathutils.geometry.box_fit_2d(points)
    return find_min_rotate_angle(align_angle_pre)


def calc_min_align_angle_pt(points):
    align_angle_pre = mathutils.geometry.box_fit_2d(points)
    return find_min_rotate_angle(align_angle_pre)


def get_cursor_location() -> Vector:
    if bpy.context.area.ui_type == "UV":
        return bpy.context.space_data.cursor_location.copy()
    for window in bpy.context.window_manager.windows:
        screen = window.screen
        for area in screen.areas:
            if area.ui_type == "UV":
                return area.spaces.active.cursor_location.copy()
    print("UniV: Not found cursor location, used zero coordinates.")  # TODO: Replace with log
    return Vector((0.0, 0.0))


def get_mouse_pos(context, event):
    return Vector(context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y))


def get_tile_from_cursor() -> Vector | None:
    return Vector((math.floor(val) for val in get_cursor_location()))


def set_cursor_location(loc):
    if bpy.context.area.ui_type == "UV":
        bpy.context.space_data.cursor_location = loc
    for window in bpy.context.window_manager.windows:
        screen = window.screen
        for area in screen.areas:
            if area.ui_type == "UV":
                area.spaces.active.cursor_location = loc
                return


def update_area_by_type(area_type: "typing.Literal['VIEW_3D', 'IMAGE_EDITOR']" = "VIEW_3D"):
    for window in bpy.context.window_manager.windows:
        screen = window.screen
        for area in screen.areas:
            if area.type == area_type:
                area.tag_redraw()


def get_view3d_camera_data(v3d: bpy.types.SpaceView3D, rv3d: bpy.types.RegionView3D):
    #  establish the camera object,
    #  so we can default to view mapping if anything is wrong with it
    if rv3d.view_perspective == "CAMERA" and v3d.camera and v3d.camera.type == "CAMERA":
        return v3d.camera.data
    return None


def calc_any_unique_obj() -> list[bpy.types.Object]:
    # Get unique umeshes without uv

    if bpy.context.mode == "EDIT_MESH":
        return list(bpy.context.objects_in_mode_unique_data)
    else:
        from collections import defaultdict

        objects = []
        data_and_objects: defaultdict[bpy.types.Mesh, list[bpy.types.Object]] = defaultdict(list)

        for obj in bpy.context.selected_objects:
            if obj.type == "MESH":
                data_and_objects[obj.data].append(obj)

        for data, objs in data_and_objects.items():
            objs.sort(key=lambda a: a.name)
            objects.append(objs[0])
        return objects


def get_hv_constraints(corners, attr) -> tuple[list[BMLoop], list[BMLoop]]:
    h_corners = []
    v_corners = []

    for crn in corners:
        crn_e = crn.edge
        edge_bits: int = crn_e[attr]

        if edge_bits:
            for i, crn_l in enumerate(crn_e.link_loops):
                if crn == crn_l:
                    if i == 16:
                        break

                    shift = i * 2
                    bits = (edge_bits >> shift) & 3
                    if bits == 2:  # vertical
                        v_corners.append(crn)
                    elif bits == 3:  # horizontal
                        h_corners.append(crn)
                    break

    return h_corners, v_corners


def get_selected_object_with_instances(*, only_uv=False, with_faces=False) -> list[tuple[bpy.types.Object, list[bpy.types.Object]]]:
    """Get unique selected meshes with/without uv and get selected/visible/hidden instances (non-included)"""

    objects = []
    if bpy.context.mode == "EDIT_MESH":
        objects.extend(bpy.context.objects_in_mode_unique_data)
        if bpy.context.active_object in bpy.context.objects_in_mode_unique_data:
            objects.remove(bpy.context.active_object)
            objects.insert(0, bpy.context.active_object)

    else:
        from collections import defaultdict

        selected = bpy.context.selected_objects[:]
        active = bpy.context.active_object
        if active:
            selected.insert(0, active)  # Set active to first

        data_and_objects: defaultdict[bpy.types.Mesh, list[bpy.types.Object]] = defaultdict(list)
        for obj in selected:
            if obj.type == "MESH":
                data_and_objects[obj.data].append(obj)

        for data, objs in data_and_objects.items():
            objects.append(objs[0])


    if only_uv:
        objects = [obj for obj in objects if obj.data.uv_layers]
    if with_faces:
        objects = [obj for obj in objects if obj.data.polygons]

    ret = []
    for tar_obj in objects:
        instances = []
        for inst_obj in bpy.data.objects:
            if inst_obj.type != "MESH":
                continue

            if tar_obj.data != inst_obj.data or tar_obj == inst_obj:
                continue
            instances.append(inst_obj)

        ret.append((tar_obj, instances))

    return ret


def get_selected_object(*, only_uv=False, with_faces=False) -> list[bpy.types.Object]:
    """Get unique selected meshes"""

    objects = []
    if bpy.context.mode == "EDIT_MESH":
        objects.extend(bpy.context.objects_in_mode_unique_data)
        if bpy.context.active_object in bpy.context.objects_in_mode_unique_data:
            objects.remove(bpy.context.active_object)
            objects.insert(0, bpy.context.active_object)

    else:
        from collections import defaultdict

        selected = bpy.context.selected_objects[:]
        active = bpy.context.active_object
        if active:
            selected.insert(0, active)  # Set active to first

        data_and_objects: defaultdict[bpy.types.Mesh, list[bpy.types.Object]] = defaultdict(list)
        for obj in selected:
            if obj.type == "MESH":
                data_and_objects[obj.data].append(obj)

        for data, objs in data_and_objects.items():
            objects.append(objs[0])

    if only_uv:
        objects = [obj for obj in objects if obj.data.uv_layers]
    if with_faces:
        objects = [obj for obj in objects if obj.data.polygons]

    return objects


def get_trim_bboxes():
    from .. import preferences

    trim_slot = preferences.prefs().get_active_trim_slot()
    return [trim.to_bbox() for trim in trim_slot.trims_preset if trim.visible]


def has_visible_trim_bboxes():
    from .. import preferences

    pref = preferences.prefs()
    if not pref.trims_presets_slots:
        return False
    return any(trim.visible for trim in pref.get_active_trim_slot().trims_preset)


def has_visible_active_trim(report=None):
    from .. import preferences

    pref = preferences.prefs()

    if not pref.trims_presets_slots:
        if report:
            report({"WARNING"}, "Trims slots is empty")
        return False

    trim_slot = pref.get_active_trim_slot()

    trim_preset = trim_slot.trims_preset
    if not trim_preset:
        if report:
            report({"WARNING"}, "Trims preset is empty")
        return False

    idx = trim_slot.active_trim_index
    if len(trim_preset) >= idx + 1:
        if trim_preset[idx].visible:
            return True
        if report:
            report({"WARNING"}, "Active trim is invisible")
        return False

    if report:
        report({"WARNING"}, "Active trim index out of range")
    return False


def get_active_trim():
    from .. import preferences

    slot = preferences.prefs().get_active_trim_slot()
    trim: preferences.UNIV_TrimPreset = slot.trims_preset[slot.active_trim_index]
    return trim


def is_pro_version_support():
    """Check Pro version support and sanitize Trim System"""
    try:
        from .. import univ_pro

        return True
    except ImportError:
        from .. import preferences

        if preferences.prefs().use_trims:
            preferences.prefs().use_trims = False
        return False


def get_inplace_trim_by_isl(bboxes, isl):
    isl_bbox = isl.bbox
    isl_center = isl_bbox.center

    idx = -1
    min_dist = float("inf")

    for i, bb in enumerate(bboxes):
        if isl_center in bb:
            for l_a, l_b in reshape_to_pair(bb.draw_data_lines()):
                _, dist = intersect_point_line_segment(isl_center, l_a, l_b)
                if dist < min_dist:
                    min_dist = dist
                    idx = i

    # TODO: Get by BBox.isect (by area coverage) ???
    if idx == -1:
        for i, bb in enumerate(bboxes):
            for l_a, l_b in reshape_to_pair(bb.draw_data_lines()):
                _, dist = intersect_point_line_segment(isl_center, l_a, l_b)
                if dist < min_dist:
                    min_dist = dist
                    idx = i

    return idx


def get_nearest_contained_bbox_idx(bboxes, pt):
    """NOTE: The bbox index needs to be checked for the value -1."""
    isl_center = pt

    idx = -1
    min_dist = float("inf")

    for i, bb in enumerate(bboxes):
        if isl_center in bb:
            dist = bb.distance(isl_center)
            if dist < min_dist:
                min_dist = dist
                idx = i

    return idx


def get_transform_from_box(
    src: "utypes.BBox",
    tar: "utypes.BBox",
    axis: str = "XY",
    pad: float = 0.0,
    use_crop: bool = True,
) -> tuple[Vector, Vector, Vector]:
    # Padding may be too large for small trims, and if the length is exceeded, it causes negative scaling.
    # Therefore, attenuate the padding.
    pad_x = attenuate_padding(pad, tar.width)
    pad_y = attenuate_padding(pad, tar.height)

    w = src.width
    h = src.height
    scale_x = ((tar.width - pad_x) / w) if w else 1
    scale_y = ((tar.height - pad_y) / h) if h else 1

    if use_crop:
        if axis == "XY":
            scale_x = scale_y = min(scale_x, scale_y)
        elif axis == "X":
            scale_x = scale_y = scale_x
        else:
            scale_x = scale_y = scale_y
    else:
        if axis == "X":
            scale_y = 1.0
        elif axis == "Y":
            scale_x = 1.0

    pivot = src.center

    scale = Vector((scale_x, scale_y))
    src = src.copy()
    src.scale(scale)

    # Half padding.
    pad_x *= 0.5
    pad_y *= 0.5

    pos_x = wrap_line_nearest(src.min.x, src.width, tar.xmin + pad_x, tar.xmax - pad_x)
    pos_y = wrap_line_nearest(src.min.y, src.height, tar.ymin + pad_y, tar.ymax - pad_y)
    set_pos = Vector((pos_x, pos_y))

    delta = set_pos - src.min
    if axis == "X":
        delta.y = 0
    elif axis == "Y":
        delta.x = 0

    return scale, delta, pivot


def wrap_box(src: utypes.BBox, tar: utypes.BBox = utypes.BBox(0.0, 1.0, 0.0, 1.0)) -> Vector:

    pos_x = wrap_line_nearest(src.min.x, src.width, tar.xmin, tar.xmax)
    pos_y = wrap_line_nearest(src.min.y, src.height, tar.ymin, tar.ymax)
    set_pos = Vector((pos_x, pos_y))

    delta = set_pos - src.min

    return delta


def list_discard(lst, elem):
    try:
        idx = lst.idx(elem)
    except ValueError:
        return  # Not found, nothing to do
    end = len(lst) - 1
    if idx != end:
        lst[idx] = lst[end]
    lst.pop()

def list_rotate(seq: list, n: int):
    if n:
        n = -n % len(seq)
        seq[:] = seq[n:] + seq[:n]
