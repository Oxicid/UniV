# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


import bpy
import gpu
import math
import bmesh
import contextlib
import itertools

from mathutils import Vector
from gpu_extras.batch import batch_for_shader

from . import shaders
from . import mesh_extract
from .. import fastapi
from .text import TextDraw
from .. import utypes
from .. import utils
from ..utypes import UMesh
from ..preferences import univ_settings, prefs
from .lines import LinesDrawSimple, LinesDrawSimple3D, DotLinesDrawSimple, SegmentsDrawSimple


class DrawerNonSyncSelectProcessing:
    @staticmethod
    def draw_fn_2d(shader, batch, verts_lines_color, world_matrix):
        verts_lines_shader, tris_shader = shader
        verts_lines_batch, tris_batch = batch

        shaders.blend_set_alpha()
        view_3d_theme = bpy.context.preferences.themes[0].view_3d
        shaders.set_point_size(view_3d_theme.vertex_size + 1.0)
        edge_width = getattr(view_3d_theme, "edge_width", 1.0) + 1.0
        shaders.set_line_width(edge_width)

        gpu.state.depth_test_set(
            "ALWAYS" if univ_settings().overlay_toggle_xray else "LESS"
        )  # enable deps-test
        gpu.state.depth_mask_set(True)  # write in depth-buffer

        if tris_batch:
            tris_shader.bind()
            rv3d = bpy.context.region_data
            mvp = rv3d.perspective_matrix @ world_matrix
            tris_shader.uniform_float("mvp", mvp)

            normal_matrix = world_matrix.to_3x3().inverted_safe().transposed()
            tris_shader.uniform_float("normal_matrix", normal_matrix)

            view_dir = rv3d.view_rotation @ Vector((0.0, 0.0, 1.0))
            tris_shader.uniform_float("light_dir", view_dir.xy)

            tris_batch.draw(tris_shader)

        gpu.state.depth_test_set("ALWAYS")  # enable deps-test
        gpu.state.depth_mask_set(True)
        if verts_lines_batch:
            verts_lines_shader.bind()
            verts_lines_shader.uniform_float("color", verts_lines_color)
            try:
                # TODO: Split shaders by elem mode
                shaders.set_line_width_vk(verts_lines_shader, edge_width)
            except:  # noqa
                pass
            rv3d = bpy.context.region_data

            with gpu.matrix.push_pop():
                gpu.matrix.load_projection_matrix(rv3d.window_matrix)
                gpu.matrix.load_matrix(rv3d.view_matrix @ world_matrix)
                verts_lines_batch.draw(verts_lines_shader)

        shaders.set_point_size(1)
        shaders.set_line_width(1)
        shaders.blend_set_none()

    @staticmethod
    def data_to_batch(data, shader):
        verts_lines, (tris, normals) = data
        verts_lines_shader, tris_shader = shader

        if not verts_lines and not tris:
            return None

        verts_lines_batch = None
        tris_batch = None
        match bpy.context.tool_settings.uv_select_mode:
            case "VERTEX":
                if verts_lines:
                    verts_lines_batch = batch_for_shader(
                        verts_lines_shader, "POINTS", {"pos": verts_lines}
                    )
            case "EDGE":
                if verts_lines:
                    verts_lines_batch = batch_for_shader(
                        verts_lines_shader, "LINES", {"pos": verts_lines}
                    )

        if tris:
            tris_batch = batch_for_shader(tris_shader, "TRIS", {"pos": tris, "normal": normals})

        if verts_lines_batch or tris_batch:
            return verts_lines_batch, tris_batch
        return None

    @staticmethod
    def get_color():
        if bpy.context.tool_settings.uv_select_mode == "VERTEX":
            return univ_settings().overlay_3d_uv_vert_color
        else:
            return univ_settings().overlay_3d_uv_edge_color

    @classmethod
    def update_color(cls):
        for idx, drawer in enumerate(Drawer3D.drawers):
            if drawer is cls.draw_fn_2d:
                shader, c = Drawer3D.shaders_with_color[idx]
                color = cls.get_color()
                Drawer3D.shaders_with_color[idx] = (shader, color)
        for draw_calls in Drawer3D.draw_objects.values():
            for draw_call in draw_calls:
                if draw_call.draw_fn is cls.draw_fn_2d:
                    draw_call.color = cls.get_color()

    @staticmethod
    def get_shader():
        if bpy.context.tool_settings.uv_select_mode == "VERTEX":
            return (
                shaders.POINT_UNIFORM_COLOR_3D,
                shaders.FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT,
            )
        else:
            return (
                shaders.POLYLINE_UNIFORM_COLOR_3D,
                shaders.FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT,
            )

    @staticmethod
    def is_enable():
        try:
            from ..univ_pro import version

            return univ_settings().overlay_3d_enable
        except ImportError:
            return False


class DrawCallSeams2D:
    def __init__(self, batch: gpu.types.GPUBatch):
        self.shader = shaders.POLYLINE_UNIFORM_COLOR_2D
        self.color = prefs().overlay_2d_uv_edge_seam_color
        self.batch = batch
        # To avoid iterating over all mesh elements again,
        # UniV operators can control Update by adding extended draw elements on top of existing draw elements.
        # self.coords_extend = []
        # self.batch_extend = None

    def __call__(self):
        shaders.blend_set_alpha()
        shaders.depth_test_set_less()
        shaders.set_line_width(4)

        self.shader.bind()
        self.shader.uniform_float("color", self.color)
        shaders.set_line_width_vk(self.shader, 4.0)
        self.batch.draw(self.shader)
        # if self.batch_extend:
        #     self.batch_extend.draw(self.shader)

        shaders.set_line_width(1)
        shaders.depth_test_set_none()
        shaders.blend_set_none()

    @classmethod
    def init(cls, umesh: UMesh) -> "DrawCallSeams2D | None":
        if fastapi.FastAPI.lib:
            data = fastapi.ExtractData.extract_seams_data(umesh)
        else:
            data = mesh_extract.extract_seams_umesh(umesh)

        if prefs().overlay_2d_uv_seam_edge_pixelize:
            data = cls.pixelize_seams(data)

        if len(data):
            return cls(batch_for_shader(shaders.POLYLINE_UNIFORM_COLOR_2D, "LINES", {"pos": data}))
        return None

    @staticmethod
    def get_color():
        return prefs().overlay_2d_uv_edge_seam_color

    @staticmethod
    def is_enable():
        try:
            from ..univ_pro import version

            return univ_settings().overlay_2d_enable
        except ImportError:
            return False

    @staticmethod
    def pixelize_seams(data):
        pref = prefs()
        res = min(int(pref.size_x), int(pref.size_y))

        if res > 512:
            return data

        import numpy as np
        from .. import utils

        cell = np.float32(1.0 / res)

        if isinstance(data, np.ndarray):
            arr = np.ascontiguousarray(data, dtype=np.float32)
        else:
            arr = np.array([v.to_tuple() for v in data], dtype=np.float32)

        arr = arr.reshape(-1, 2, 2)

        # Start and end points of every segment.
        a = arr[:, 0]
        b = arr[:, 1]
        vec = b - a

        dx = np.abs(vec[:, 0])
        dy = np.abs(vec[:, 1])

        min_delta = np.minimum(dx, dy)
        max_delta = np.maximum(dx, dy)
        steps = np.maximum(1, (max_delta * res).astype(np.int64))

        # Optimize segments by cardinal and diagonal angles.
        ANGLES_BY_SIZE = {128: 0.1, 256: 0.05, 512: 0.025}
        ANGLE = math.radians(ANGLES_BY_SIZE.get(res, 0.025))
        AXIS_TOL = np.float32(math.tan(ANGLE))
        DIAGONAL_TOL = np.float32(math.tan(math.radians(15.0)))

        axis_aligned = min_delta <= max_delta * AXIS_TOL
        diagonal = min_delta >= max_delta * DIAGONAL_TOL
        optimized = axis_aligned | diagonal

        # Optimize segments by large length.
        length_sq = utils.np_vec_dot(vec, vec)
        optimized |= length_sq > 4.0

        # Optimize single steps.
        optimized |= steps <= 1

        # Pixelize endpoints for cardinal segments.
        pixel_a = np.round(a * res) * cell
        pixel_b = np.round(b * res) * cell

        segments = []

        # Cardinal, diagonal, large, and small segments don't need intermediate points.
        if np.any(optimized):
            cardinal_a = pixel_a[optimized]
            cardinal_b = pixel_b[optimized]

            seg = np.empty((len(cardinal_a) * 2, 2), dtype=np.float32)
            seg[0::2] = cardinal_a
            seg[1::2] = cardinal_b

            segments.append(seg)

        for i in np.flatnonzero(~optimized):
            num_steps = steps[i]
            t = (np.arange(num_steps + 1, dtype=np.float32) / num_steps)[:, None]

            pts = a[i] + t * vec[i]
            pts = np.round(pts * res) * cell

            seg = np.empty((num_steps * 2, 2), dtype=np.float32)
            seg[0::2] = pts[:-1]
            seg[1::2] = pts[1:]

            segments.append(seg)

        if segments:
            return np.concatenate(segments)
        else:
            return np.empty((0, 2), dtype=np.float32)


class DrawCallConstraints2D:
    def __init__(self, batch_h: gpu.types.GPUBatch | None, batch_v: gpu.types.GPUBatch | None, batch_d: gpu.types.GPUBatch | None):
        self.shader = shaders.POLYLINE_UNIFORM_COLOR_2D
        # NOTE: The original `color` block is referenced directly,
        #  so color changes are reflected automatically without requiring an explicit `update` call.
        pref = prefs()
        self.color_h = pref.overlay_2d_uv_edge_h_constraints_color
        self.color_v = pref.overlay_2d_uv_edge_v_constraints_color
        self.color_d = pref.overlay_2d_uv_edge_d_constraints_color

        self.batch_h = batch_h
        self.batch_v = batch_v
        self.batch_d = batch_d

    def __call__(self):
        shaders.blend_set_alpha()
        shaders.depth_test_set_less()
        shaders.set_line_width(2)

        self.shader.bind()
        shaders.set_line_width_vk(self.shader, 2)

        if self.batch_h:
            self.shader.uniform_float("color", self.color_h)
            self.batch_h.draw(self.shader)

        if self.batch_v:
            self.shader.uniform_float("color", self.color_v)
            self.batch_v.draw(self.shader)

        if self.batch_d:
            self.shader.uniform_float("color", self.color_d)
            self.batch_d.draw(self.shader)

        shaders.set_line_width(1)
        shaders.depth_test_set_none()
        shaders.blend_set_none()

    @classmethod
    def init(cls, umesh: UMesh) -> "DrawCallConstraints2D | None":
        constraints_attr = umesh.bm.edges.layers.int.get("univ_constraints")
        if not constraints_attr:
            return None

        if fastapi.FastAPI.lib:
            v_coords, h_coords, d_coords = fastapi.ExtractData.extract_constraints_data(umesh, constraints_attr)  # fmt: skip
        else:
            v_coords, h_coords, d_coords = cls.extract_data(umesh, constraints_attr)

        if not (len(h_coords) or len(v_coords) or len(d_coords)):
            return None

        h_batch = None
        v_batch = None
        d_batch = None

        if len(h_coords):
            h_batch = batch_for_shader(
                shaders.POLYLINE_UNIFORM_COLOR_2D, "LINES", {"pos": h_coords}
            )
        if len(v_coords):
            v_batch = batch_for_shader(
                shaders.POLYLINE_UNIFORM_COLOR_2D, "LINES", {"pos": v_coords}
            )
        if len(d_coords):
            d_batch = batch_for_shader(
                shaders.POLYLINE_UNIFORM_COLOR_2D, "LINES", {"pos": d_coords}
            )
        return cls(h_batch, v_batch, d_batch)

    @staticmethod
    def is_enable():
        try:
            from .. import univ_pro

            return univ_settings().overlay_2d_enable
        except ImportError:
            return False

    @staticmethod
    def extract_data(umesh: UMesh, attr):
        """"""
        v_coords = []
        h_coords = []
        d_coords = []
        v_coords_append = v_coords.append
        h_coords_append = h_coords.append
        d_coords_append = d_coords.append

        uv = umesh.uv
        if umesh.is_full_face_selected:
            for e in umesh.bm.edges:
                edge_idx = e[attr]
                if edge_idx:
                    for crn in getattr(e, "link_loops", ()):
                        bits = edge_idx & 3

                        if bits == 2:  # vertical
                            v_coords_append(crn[uv].uv)
                            v_coords_append(crn.link_loop_next[uv].uv)
                        elif bits == 3:  # horizontal
                            h_coords_append(crn[uv].uv)
                            h_coords_append(crn.link_loop_next[uv].uv)
                        elif bits == 1:  # diagonal
                            d_coords_append(crn[uv].uv)
                            d_coords_append(crn.link_loop_next[uv].uv)
                        edge_idx >>= 2
        else:
            if umesh.sync:
                for e in umesh.bm.edges:
                    edge_idx = e[attr]
                    if edge_idx:
                        for crn in getattr(e, "link_loops", ()):
                            if not crn.face.hide:
                                bits = edge_idx & 3

                                if bits == 2:  # vertical
                                    v_coords_append(crn[uv].uv)
                                    v_coords_append(crn.link_loop_next[uv].uv)
                                elif bits == 3:  # horizontal
                                    h_coords_append(crn[uv].uv)
                                    h_coords_append(crn.link_loop_next[uv].uv)
                                elif bits == 1:  # diagonal
                                    d_coords_append(crn[uv].uv)
                                    d_coords_append(crn.link_loop_next[uv].uv)
                            edge_idx >>= 2
            else:
                if umesh.is_full_face_deselected:
                    return [], []
                for e in umesh.bm.edges:
                    edge_idx = e[attr]
                    if edge_idx:
                        for crn in getattr(e, "link_loops", ()):
                            if crn.face.select:
                                bits = edge_idx & 3

                                if bits == 2:  # vertical
                                    v_coords_append(crn[uv].uv)
                                    v_coords_append(crn.link_loop_next[uv].uv)
                                elif bits == 3:  # horizontal
                                    h_coords_append(crn[uv].uv)
                                    h_coords_append(crn.link_loop_next[uv].uv)
                                elif bits == 1:  # diagonal
                                    d_coords_append(crn[uv].uv)
                                    d_coords_append(crn.link_loop_next[uv].uv)
                            edge_idx >>= 2

        return v_coords, h_coords, d_coords


class DrawCallFlipped2D:
    def __init__(self, batch: gpu.types.GPUBatch):
        self.shader = shaders.UNIFORM_COLOR_2D
        # NOTE: The original `color` block is referenced directly,
        #  so color changes are reflected automatically without requiring an explicit `update` call.
        self.color = prefs().overlay_2d_uv_flipped_face_color
        self.batch = batch

    def __call__(self):
        shaders.blend_set_alpha()
        shaders.depth_test_set_less()

        self.shader.bind()
        self.shader.uniform_float("color", self.color)
        self.batch.draw(self.shader)

        shaders.depth_test_set_none()
        shaders.blend_set_none()

    @classmethod
    def init(cls, umesh: UMesh) -> "DrawCallFlipped2D | None":
        if fastapi.FastAPI.lib:
            try:
                tris = fastapi.ExtractData.extract_flipped_2d_data(umesh)  # fmt: skip
            except OSError:
                # TODO: BLI_memarena_new handles mutexes incorrectly on the first call in Blender 5.0 and earlier.
                #  This needs to be fixed, or a custom arena implementation should be created.
                tris = cls.extract_data(umesh)
        else:
            tris = cls.extract_data(umesh)

        if not len(tris):
            return None

        batch_tris = batch_for_shader(shaders.UNIFORM_COLOR_2D, "TRIS", {"pos": tris})
        return cls(batch_tris)

    @staticmethod
    def extract_data(umesh: UMesh):
        """"""
        tris = []
        tris_append = tris.append

        from ..utils import calc_signed_face_area_uv, calc_visible_uv_faces_iter
        uv = umesh.uv

        for f in calc_visible_uv_faces_iter(umesh):
            if calc_signed_face_area_uv(f, uv) < 0.0:
                corners = [crn[uv].uv for crn in f.loops]
                n = len(corners)
                if n == 4:
                    l1, l2, l3, l4 = corners
                    tris_append(l1)
                    tris_append(l2)
                    tris_append(l3)
                    tris_append(l3)
                    tris_append(l4)
                    tris_append(l1)
                elif n == 3:
                    tris.extend(corners)
                else:
                    first_crn = corners[0]
                    for i in range(1, n - 1):
                        tris_append(first_crn)
                        tris_append(corners[i])
                        tris_append(corners[i + 1])

        return tris


from mathutils.geometry import intersect_line_line_2d

class AdvLine:
    def __init__(self, a: Vector, b: Vector, idx: int):
        self.a = a
        self.b = b
        self.idx = idx
        self.flag = 0
        self.next = self

    def angle(self, other, fallback: float) -> float:
        return self.vec.angle(other.vec, fallback)

    def angle_signed(self, other, fallback: float) -> float:
        return self.vec.angle_signed(other.vec, fallback)

    @property
    def vec(self):
        v = (self.b-self.a)
        v.normalize()
        return v

    @property
    def length(self):
        return (self.b-self.a).length


    @property
    def bna(self):
        raise NotImplementedError()

    @bna.setter
    def bna(self, pt):
        """Set points position to `self.b` and `self.next.a`"""
        self.b[:] = self.next.a[:] = pt

    def isect_with_prolongation(self, other, offset: float, multiplayer: float=2.0):

        return intersect_line_line_2d(
            self.a,
            self.b + (self.vec * (offset * multiplayer)),
            other.a - (other.vec * (offset * multiplayer)),
            other.b,
        )

    def isect_with_first_prolongation(self, other, offset: float, multiplayer: float=2.0):

        return intersect_line_line_2d(
            self.a,
            self.b + (self.vec * (offset * multiplayer)),
            other.a,
            other.b,
        )

    def isect(self, other):
        return intersect_line_line_2d(self.a, self.b, other.a, other.b)

    def collapse_to_next(self):
        nxt = self.next
        assert self is not nxt
        self.b = nxt.b
        self.next = nxt.next

        # Helping GC?
        nxt.next = None

    @property
    def is_valid(self):
        return (self is not self.next) and self.next

    def __len__(self):
        n = 1
        line = self
        while True:
            next_elem = line.next
            if next_elem is self:
                break
            n+=1
            line = next_elem
        return n

    def lines_iter(self):
        yield self

        line = self.next
        while line is not self:
            yield line
            line = line.next

    def is_reducible_angle(self):
        return self.vec.angle_signed(self.next.vec, 0.0) > 0.0

    def size_greater_then(self, v: int):
        return any(i > v for i, _ in enumerate(self.lines_iter(), start=1))

    def size_less_then(self, size: int):
        return not any(i > size for i, _ in enumerate(self.lines_iter(), start=1))

    def offset_line_with_prolongation(self, offset: float):
        # offset
        vec = self.vec
        n = vec.orthogonal()
        n *= offset

        self.a += n
        self.b += n

        self.a += vec * offset
        self.b -= vec * offset

    def point_is_left(self, c) -> bool:
        return (self.b - self.a).cross(c - self.a) > 0.0

from ..utils import polyfill_beautify_2d
def polyfill_add_to_buffer_2d(points, tris):
    for a, b, c in polyfill_beautify_2d(points):
        tris.append(points[a])
        tris.append(points[b])
        tris.append(points[c])

class DrawCallPadding2D:
    def __init__(self, batch_tris: gpu.types.GPUBatch, batch_lines: gpu.types.GPUBatch | None):
        self.shader = shaders.UNIFORM_COLOR_2D
        # NOTE: The original `color` block is referenced directly,
        #  so color changes are reflected automatically without requiring an explicit `update` call.
        self.color = prefs().overlay_2d_uv_padding_color
        self.batch_tris = batch_tris
        self.batch_lines = batch_lines

    def __call__(self):
        shaders.blend_set_alpha_premult()
        # shaders.depth_test_set_less()

        self.shader.bind()
        self.shader.uniform_float("color", self.color)
        self.batch_tris.draw(self.shader)
        if self.batch_lines:
            self.shader.uniform_float("color", Vector(self.color) * 1.4)
            self.batch_lines.draw(self.shader)

        # shaders.depth_test_set_none()
        shaders.blend_set_none()

    @classmethod
    def init(cls, umesh: UMesh) -> "DrawCallPadding2D | None":
        # if fastapi.FastAPI.lib:
        #     try:
        #         tris = fastapi.ExtractData.extract_flipped_2d_data(umesh)  # fmt: skip
        #     except OSError:
        #         # TODO: BLI_memarena_new handles mutexes incorrectly on the first call in Blender 5.0 and earlier.
        #         #  This needs to be fixed, or a custom arena implementation should be created.
        #         tris = cls.extract_data(umesh)
        # else:

        tris, lines_ = cls.extract_data(umesh,
                                        utils.get_pad() / 2.0 if prefs().overlay_2d_is_half_padding else utils.get_pad())

        if not len(tris):
            return None

        batch_tris = batch_for_shader(shaders.UNIFORM_COLOR_2D, "TRIS", {"pos": tris})
        if len(lines_):
            batch_lines = batch_for_shader(shaders.POLYLINE_UNIFORM_COLOR_2D, "LINES", {"pos": lines_})
        else:
            batch_lines = None

        return cls(batch_tris, batch_lines)

    @classmethod
    def extract_data(cls, umesh: UMesh, padding, abs_tol = 0.01):
        if umesh.aspect > 1.0:
            padding *= umesh.aspect

        tris = []
        lines_ = []
        local_offset = -padding
        for seg in utypes.Segments.from_all_border_corners_fast_iter(umesh):
            line, is_outer, seg_signed_area_uv, points = cls.get_initialize_lines_from_reduced_segment_by_angle(seg, umesh, abs_tol)  # NOTE: That remove co-planars, usefully for isect.

            # Zero length or non-manifold case.
            if not line:
                if points:
                    bb = utypes.BBox.calc_bbox(points)
                    bb.xmin -= padding
                    bb.xmax += padding
                    bb.ymin -= padding
                    bb.ymax += padding

                    tris.extend(bb.draw_data_tris())
                    lines_.extend(bb.draw_data_lines())
                continue

            if not math.isclose(seg_signed_area_uv, 0, abs_tol=0.00001):
                line = cls.reduce(line, padding, abs_tol, is_outer, 1.6)

            # Filled case.
            if not is_outer:
                # After the reduce operation, there may be 4 (or possibly more) lines
                # left that have not been reduced because the sign has changed.

                if line.size_less_then(3):
                    polyfill_add_to_buffer_2d(points, tris)
                    continue

                if all(not l.is_reducible_angle() for l in line.lines_iter()):
                    new_signed_area = sum(l.a.cross(l.b) for l in line.lines_iter())
                    if (seg_signed_area_uv < 0.0) != (new_signed_area < 0.0):
                        polyfill_add_to_buffer_2d(points, tris)
                        continue


            for l in line.lines_iter():
                l.offset_line_with_prolongation(local_offset)

            line = cls.final_clip_from_offset_lines(line, padding, is_outer, seg_signed_area_uv)

            if not is_outer:
                if line.size_less_then(3):
                    polyfill_add_to_buffer_2d(points, tris)
                    continue
                else:
                    points_ = []
                    for l in line.lines_iter():
                        points_.append(l.a)
                        points_.append(l.b)
                    new_area = utils.calc_signed_area_uv_from_points_unnormalized(points_)
                    if (seg_signed_area_uv <= 0.0) != (new_area <= 0.0):
                        polyfill_add_to_buffer_2d(points, tris)
                        continue

            cls.fill_lines_and_tris_from_segment(line, points, lines_, tris, umesh.aspect)

        return tris, lines_


    @classmethod
    def final_clip_from_offset_lines(cls, lead_line: AdvLine, offset: float, is_outer: bool, seg_signed_area_uv: float):
        has_potential_self_isect = False
        for line in lead_line.lines_iter():
            isect = line.isect_with_prolongation(line.next, offset)
            if isect:
                line.bna = isect
            elif not has_potential_self_isect:
                if line.is_reducible_angle():
                    has_potential_self_isect = True

        if not has_potential_self_isect:
            return lead_line

        if math.isclose(seg_signed_area_uv, 0, abs_tol=0.00001):
            return lead_line

        lead_line = max(lead_line.lines_iter(), key=lambda l: l.length)

        size = len(lead_line)
        while True:
            is_collapsed = False
            for first_line in lead_line.lines_iter():
                if first_line.flag:
                    continue

                first_line_n = first_line.next
                next_lines = []
                to_break = False

                max_steps = min(size-4 if is_outer else size-2, 10)
                max_steps = max(0, max_steps)
                for isect_line in itertools.islice(first_line.lines_iter(), max_steps):
                    if isect_line is first_line:
                        continue
                    next_lines.append(isect_line)
                    if isect_line is first_line_n :
                        continue

                    # Full iterated, break.
                    if isect_line.next is first_line:
                        break

                    isect = first_line.isect(isect_line)
                    if isect:

                        points_a = [isect, first_line.b]
                        for inner_line in next_lines:
                            points_a.append(inner_line.a)
                            points_a.append(inner_line.b)
                        points_a.pop()

                        # Check the intersection 1–2 steps ahead. If the segment has a positive signed area, remove the corresponding parts.
                        # Intersections alone are not sufficient for removal without checking the signed area, as they may represent valid segments.
                        # Intersections are still needed for users, for visual analysis.
                        signed_area = utils.calc_signed_area_uv_from_points_unnormalized(points_a)

                        if signed_area >= 0:
                            for _ in range(len(next_lines)-1):
                                size -= 1
                                first_line.collapse_to_next()
                            first_line.bna = isect

                            first_line.next.flag = 1
                            lead_line = first_line.next.next
                        else:
                            lead_line = lead_line.next
                        is_collapsed = True
                        to_break = True
                        break

                first_line.flag = 1
                if to_break:
                    break

            if not is_collapsed:
                break
        return lead_line

    @staticmethod
    def fill_lines_and_tris_from_segment(line: AdvLine, points: list[Vector], lines_: list[Vector], tris: list[Vector], aspect: float):
        if aspect != 1.0:
            aspect_mul = Vector((1.0 / aspect, 1.0))
            for l in line.lines_iter():
                l.a *= aspect_mul
                l.b *= aspect_mul

        for l in line.lines_iter():
            a = l.a
            b = l.b
            lines_.append(a)
            lines_.append(b)

            # Non-linked case.
            c = l.next.a
            if b != c:

                lines_.append(b)
                lines_.append(c)

                tris.append(b)
                tris.append(points[l.next.idx])
                tris.append(c)

            if l.idx + 1 == l.next.idx:
                # Add quad.
                c = points[l.idx]
                d = points[l.next.idx]

                tris.append(c)
                tris.append(b)
                tris.append(a)

                tris.append(c)
                tris.append(d)
                tris.append(b)
            elif l.idx < l.next.idx:
                points_slice = points[l.idx:l.next.idx + 1]
                points_slice.insert(0, a)
                points_slice.append(b)
                polyfill_add_to_buffer_2d(points_slice, tris)
            else:
                if l.next.idx == 0 and l.idx == len(points)-1:
                    # Add quad.
                    c = points[l.idx]
                    d = points[l.next.idx]

                    tris.append(c)
                    tris.append(b)
                    tris.append(a)

                    tris.append(c)
                    tris.append(d)
                    tris.append(b)
                else:
                    points_slice = [a] + points[l.idx:] + points[:l.next.idx + 1] + [b]
                    polyfill_add_to_buffer_2d(points_slice, tris)

    @classmethod
    def reduce(cls, line: AdvLine, offset: float, abs_tol: float, is_outer: bool, offs_mult: float) -> AdvLine:
        if not is_outer:
            offset *= offs_mult
            line = cls.reduce_by_bidirectional_length(line, offset, abs_tol)
            line = cls.reduce_by_length(line, offset*0.8, abs_tol)
            line = cls.reduce_by_endpoints_distance(line, offset, abs_tol)
            line = cls.reduce_small_sharp_edges_by_two_step(line, offset, abs_tol)
        else:
            line = cls.reduce_by_bidirectional_length(line, offset, abs_tol)
            line = cls.reduce_small_sharp_edges_by_two_step(line, offset, abs_tol)
            line = cls.reduce_by_length(line, offset*0.8, abs_tol)
            line = cls.reduce_by_endpoints_distance(line, offset, abs_tol)
        return line

    @classmethod
    def reduce_small_sharp_edges_by_two_step(cls, first: AdvLine, offset: float, abs_tol: float):
        # Collapse by two length.
        reduce_by_angle = False
        while True:
            is_collapsed = False

            for line in first.lines_iter():
                line_n = line.next
                line_nn = line_n.next
                if (line is line_n) or (line is line_nn):
                    is_collapsed = False
                    break

                if (not line.is_reducible_angle()) and line_n.is_reducible_angle():
                    if line.point_is_left(line_nn.b):
                        tmp_line = AdvLine(line_nn.a.copy(), line_nn.b.copy(), 0)

                        angle = line_n.angle_signed(tmp_line, 0.0)
                        utils.rotate_2d([tmp_line.b], -angle, tmp_line.a)  # Rotate `line_nn` like `line_n`.

                        isect = line.isect_with_prolongation(tmp_line, offset, 0.8)

                        if isect:
                            line.collapse_to_next()
                            line.bna = isect
                            first = line
                            is_collapsed = True
                            reduce_by_angle = True
                            break

            if not is_collapsed:
                break
        if reduce_by_angle:
            first = cls.reduce_by_angle(first, abs_tol)
        return first

    @classmethod
    def reduce_by_bidirectional_length(cls, first: AdvLine, offset: float, abs_tol: float):
        # Collapse by two length.
        reduce_by_angle = False
        while True:
            is_collapsed = False

            for line in first.lines_iter():
                line_n = line.next
                if line is line_n:
                    # is_collapsed = False
                    break

                if line.is_reducible_angle():
                    if line.length <= offset and line_n.length <= offset:
                        line_nn = line_n.next
                        if line_nn.length <= offset and line_nn.is_reducible_angle():
                            mid_value = line_nn.a.lerp(line_nn.b, 0.5)
                            line.collapse_to_next()
                            line.b[:] = mid_value
                            line.next.a[:] = mid_value
                        else:
                            line.collapse_to_next()
                        first = line
                        is_collapsed = True
                        reduce_by_angle = True
                        break

            if not is_collapsed:
                break

        if reduce_by_angle:
            first = cls.reduce_by_angle(first, abs_tol)

        return first

    @classmethod
    def reduce_by_length(cls, first: AdvLine, offset: float, abs_tol: float):
        # Collapse by single length.
        if first is first.next:
            return first

        reduce_by_angle = False
        while True:
            is_collapsed = False

            for line in first.lines_iter():
                # TODO: Reduce length like in two endpoints, with intersects.
                if line.is_reducible_angle():  # TODO: Add prolongate isect, if line.next.is_reducible_angle() and not `is_outer`
                    line_n = line.next
                    if line_n.length <= offset:


                        # If collapse edges is simply applied here, it may collapse multiple times and create an unattractive bevel on the inner segments.
                        #  If subsequent edges are subject to this kind of collapse, first try shortening them.
                        line_nn = line_n.next
                        if line.length > offset and (line_nn is not line):
                            if line_nn.length <= offset:
                                line_nnn = line_nn.next
                                if (line_nnn.length <= offset) and (line_nnn is not line):
                                    isect = line_n.isect_with_prolongation(line_nnn, offset, 2.0)

                                    # Collapse with isect or simple collapse.
                                    line_n.collapse_to_next()
                                    if isect:
                                        line_n.bna = isect
                                else:
                                    # Simple collapse.
                                    line_n.collapse_to_next()

                                first = line
                                is_collapsed = True
                                reduce_by_angle = True
                                break
                            # If `line_nn` is long, then collapse by angle
                            elif not line_n.is_reducible_angle():
                                angle = line_n.angle(line_nn, 0.0)
                                if angle <= math.radians(20):

                                    isect = line.isect_with_prolongation(line_nn, offset)
                                    if isect:
                                        line.collapse_to_next()
                                        line.bna = isect

                                        first = line
                                        is_collapsed = True
                                        reduce_by_angle = True
                                        break
                                    elif angle <= math.radians(5):
                                        line.collapse_to_next()

                                        first = line
                                        is_collapsed = True
                                        reduce_by_angle = True
                                        break

                        if line is line_n:
                            return line

                        line.collapse_to_next()

                        if line is line_n.next:
                            return line

                        first = line.next  # Replace with valid
                        is_collapsed = True
                        reduce_by_angle = True
                        break

            if not is_collapsed:
                break

        if reduce_by_angle:  # TODO: Optimize reduce by angle, use single angle reducer instantly after collapse.
            first = cls.reduce_by_angle(first, abs_tol)

        return first

    @staticmethod
    def reduce_by_angle(first: AdvLine, abs_tol: float):
        while True:
            is_collapsed = False

            for line in first.lines_iter():
                if line is line.next:
                    break

                angle = line.angle_signed(line.next, 0.0)
                if math.isclose(angle, 0.0, abs_tol=abs_tol):
                    line.collapse_to_next()
                    first = line  # Replace with valid
                    is_collapsed = True
                    break

            if not is_collapsed:
                break

        return first

    @classmethod
    def reduce_by_endpoints_distance(cls, first: AdvLine, offset: float, abs_tol: float):
        reduce_by_angle = False
        while True:
            is_collapsed = False

            for line in first.lines_iter():
                line_n = line.next
                if line_n.is_reducible_angle():
                    line_nn = line_n.next
                    if (line_n.a - line_nn.b).length <= offset:
                        if line_n is line_nn:
                            break

                        # A simple collapse can significantly alter the topology.
                        # First, check for intersections with the next two edges to achieve more stable results.
                        if not line.is_reducible_angle():
                            # Isect with line.next.next
                            if line is not line_nn:
                                isect = line.isect_with_first_prolongation(line_nn, offset)
                                if isect:
                                    line.collapse_to_next()
                                    line.bna = isect

                                    # Collapse small length.
                                    first = line.next
                                    if (first.is_reducible_angle()
                                            and (first is not first.next)
                                            and (first.length <= offset)):
                                        first.collapse_to_next()

                                    is_collapsed = True
                                    reduce_by_angle = True
                                    break

                                # Isect with line.next.next.next. Remove two edges.
                                line_nnn = line_nn.next
                                if line is not line_nnn:
                                    isect = line.isect_with_first_prolongation(line_nnn, offset)
                                    if isect:
                                        # assert not line.point_is_left(line_nnn.b)  # Impossible cases?
                                        # assert not line.isect_with_first_prolongation(line_nn, offset)
                                        line.collapse_to_next()
                                        line.collapse_to_next()
                                        line.bna = isect

                                        # Collapse small length.
                                        first = line.next
                                        if (first.is_reducible_angle()
                                                and (first is not first.next)
                                                and (first.length <= offset)):
                                            first.collapse_to_next()

                                        is_collapsed = True
                                        reduce_by_angle = True
                                        break

                        line_n.collapse_to_next()
                        first = line_n  # Replace with valid.
                        is_collapsed = True
                        reduce_by_angle = True
                        break

            if not is_collapsed:
                break

        if reduce_by_angle:
            first = cls.reduce_by_angle(first, abs_tol)
        return first



    @staticmethod
    def get_initialize_lines_from_reduced_segment_by_angle(
                s: list[bmesh.types.BMLoop], umesh: utypes.UMesh, angle_tol: float) -> tuple[AdvLine | None, bool, float, list[Vector]]:
        from math import isclose
        from ..utils import calc_signed_face_area_uv

        it = iter(s)
        uv = umesh.uv
        appended_without_check_crn_diff: Vector | None = None
        seg_signed_area_uv = 0.0
        total_linked_face_area_uv = 0.0
        circular_points: list[Vector] = []

        for crn in it:
            if appended_without_check_crn_diff:
                # Skip flat or zero length `crn` and use prev diff.
                a_ = crn[uv].uv
                curr_diff = crn.link_loop_next[uv].uv - a_
                if isclose(curr_diff.angle(appended_without_check_crn_diff, 0.0), 0.0, abs_tol=angle_tol):
                    curr_diff = appended_without_check_crn_diff
                else:
                    a = a_
                    seg_signed_area_uv += b.cross(a)  # noqa
                    circular_points.append(a)
                    total_linked_face_area_uv += calc_signed_face_area_uv(crn.face, uv)
                appended_without_check_crn_diff = None
            else:
                a = crn[uv].uv
                curr_diff = crn.link_loop_next[uv].uv - a
                circular_points.append(a)

                total_linked_face_area_uv += calc_signed_face_area_uv(crn.face, uv)

            for crn_next in it:
                b = crn_next[uv].uv
                next_diff = crn_next.link_loop_next[uv].uv - b
                # Skip flat or zero length `crn`.
                if isclose(curr_diff.angle(next_diff, 0.0), 0.0, abs_tol=angle_tol):
                    # A zero-length `crn` can ruin everything. Replace it with a potentially non-zero value.
                    if isclose(curr_diff.length, 0.0, abs_tol=0.00001):
                        curr_diff = next_diff
                else:
                    circular_points.append(b)
                    seg_signed_area_uv += a.cross(b)  # noqa
                    a = b
                    appended_without_check_crn_diff = next_diff
                    total_linked_face_area_uv += calc_signed_face_area_uv(crn.face, uv)
                    break

        size = len(circular_points)
        if size >= 3:
            # Keep crn with a length of zero or delete the flat one.
            seg_signed_area_uv += circular_points[-1].cross(circular_points[0])
            first_diff = circular_points[0] - circular_points[1]
            last_diff = circular_points[-1] - circular_points[0]
            if isclose(first_diff.angle(last_diff, 0.0), 0.0, abs_tol=angle_tol):
                if not isclose(first_diff.length, 0.0, abs_tol=0.00001):
                    circular_points[0] = circular_points.pop()
                    if size == 3:
                        return None, True, 0.0, circular_points
        else:
            if size == 1:
                circular_points.append(crn.link_loop_next[uv].uv)  # noqa
                if utils.all_equal(circular_points):
                    return None, True, 0.0, circular_points
                # For outering, for avoid `polyfill_beautify` (incorrect size).
                total_linked_face_area_uv = 1.0
                seg_signed_area_uv = 1.0

            elif size == 2:
                circular_points.append(crn_next.link_loop_next[uv].uv)  # noqa
                if utils.all_equal(circular_points) or (circular_points[1] == circular_points[2]):
                    return None, True, 0.0, circular_points
                total_linked_face_area_uv = 1.0
                seg_signed_area_uv = 0
            else:
                return None, True, 0.0, circular_points

        # Init lines.
        island_is_flipped = total_linked_face_area_uv < 0.0
        is_outer = (seg_signed_area_uv < 0.0) == island_is_flipped

        if not is_outer:
            if isclose(seg_signed_area_uv, 0, abs_tol=0.00001):
                is_outer = True
                island_is_flipped = True

        if island_is_flipped:
            # Normalize direction.
            seg_signed_area_uv = -seg_signed_area_uv
            circular_points.reverse()

        if umesh.aspect != 1.0:
            aspect_mul = Vector((umesh.aspect, 1.0))
            adv_lines = (AdvLine(a*aspect_mul, b*aspect_mul, i) for i, (a, b) in enumerate(utils.splitshift(circular_points)))
        else:
            adv_lines = (AdvLine(a.copy(), b.copy(), i) for i, (a, b) in enumerate(utils.splitshift(circular_points)))

        next_line: AdvLine | None = None
        for curr_line, next_line in utils.splitshift(adv_lines):
            curr_line.next = next_line

        return next_line, is_outer, seg_signed_area_uv, circular_points


class DrawCall3D:
    def __init__(self, draw_fn, shader, color, batch, world_matrix):
        self.draw_fn = draw_fn
        self.shader = shader
        self.color = color
        self.batch = batch
        self.world_matrix = world_matrix
        # To avoid iterating over all mesh elements again,
        # UniV operators can control Update by adding extended draw elements on top of existing draw elements.
        self.coords_extend = []
        self.batch_extend = None

    def __call__(self):
        if self.batch:
            self.draw_fn(self.shader, self.batch, self.color, self.world_matrix)
        if self.batch_extend:
            self.draw_fn(self.shader, self.batch_extend, self.color, self.world_matrix)


class TrimDrawer:
    line_shader = None
    tris_shader = None
    batch_lines = None
    batch_tris = None
    handler = None
    pause = False  # for updates

    @classmethod
    def data_to_batch(cls):
        if not cls.is_enable():
            return

        boxes_lines = []
        boxes_lines_colors = []

        boxes_tris = []
        boxes_tris_color = []
        pref = prefs()

        if pref.trims_presets_slots:
            slot = pref.get_active_trim_slot()
            active_trim = slot.active_trim_index

            line_opacity = pref.trim_line_opacity
            tris_opacity = pref.trim_tris_opacity

            from .. import utils

            aspect = utils.get_aspect_ratio()
            aspect_x = min(1.0, 1.0 / aspect)
            aspect_y = min(1.0, aspect)

            for idx, trim in enumerate(slot.trims_preset):
                if trim.visible:
                    bb = trim.to_bbox()
                    boxes_lines.extend(bb.draw_data_lines())
                    boxes_tris.extend(bb.draw_data_tris())

                    if idx == active_trim:
                        center = bb.center
                        cursor_size = trim.get_cursor_size()

                        off_x = cursor_size * aspect_x
                        off_y = cursor_size * aspect_y

                        boxes_lines.append(center - Vector((off_x, 0)))
                        boxes_lines.append(center + Vector((off_x, 0)))
                        boxes_lines.append(center - Vector((0, off_y)))
                        boxes_lines.append(center + Vector((0, off_y)))

                        boxes_lines_colors.extend([[*trim.color, line_opacity + 0.3]] * 12)
                        boxes_tris_color.extend([[*trim.color, tris_opacity + 0.15]] * 6)
                    else:
                        boxes_lines_colors.extend([[*trim.color, line_opacity]] * 8)
                        boxes_tris_color.extend([[*trim.color, tris_opacity]] * 6)

        if cls.line_shader is None:
            cls.tris_shader, cls.line_shader = cls.get_shader()
        cls.batch_lines = batch_for_shader(
            cls.line_shader, "LINES", {"pos": boxes_lines, "color": boxes_lines_colors}
        )
        cls.batch_tris = batch_for_shader(
            cls.tris_shader, "TRIS", {"pos": boxes_tris, "color": boxes_tris_color}
        )

    @staticmethod
    def get_shader():
        return shaders.SMOOTH_COLOR_2D, shaders.POLYLINE_FLAT_COLOR_2D

    @staticmethod
    def is_enable():
        try:
            from .. import univ_pro

            return univ_settings().use_trims
        except ImportError:
            return False

    @staticmethod
    def univ_drawer_2d_callback():
        if bpy.context.area.ui_type == "UV":
            line_width = prefs().trim_line_width

            shaders.blend_set_alpha()
            shaders.set_line_width(line_width)

            TrimDrawer.line_shader.bind()

            shaders.set_line_width_vk(TrimDrawer.line_shader, line_width)

            TrimDrawer.batch_lines.draw(TrimDrawer.line_shader)
            TrimDrawer.batch_tris.draw(TrimDrawer.tris_shader)

            shaders.set_line_width(1)
            shaders.blend_set_none()

    @classmethod
    def register(cls):
        cls.unregister()
        if cls.is_enable():
            cls.data_to_batch()
            cls.handler = bpy.types.SpaceImageEditor.draw_handler_add(
                cls.univ_drawer_2d_callback, (), "WINDOW", "POST_VIEW"
            )

    @classmethod
    def unregister(cls):
        if cls.handler:
            try:
                bpy.types.SpaceImageEditor.draw_handler_remove(cls.handler, "WINDOW")
            except Exception as e:
                print(e)

        cls.handler = None

    @staticmethod
    def append_handler_with_delay():
        try:
            TrimDrawer.register()
        except Exception as e:
            import traceback

            print("UniV: Failed to add a handler for Drawer2D system.", e)
            traceback.print_exc()


class DrawerSubscribeRNA:
    sync_owner = None
    uv_mode_owner = None

    @staticmethod
    def univ_uv_sync_rna_callback():
        # print('univ_uv_sync_rna_callback')
        Drawer2D.update_data(univ_settings(), bpy.context)
        Drawer3D.update_data(univ_settings(), bpy.context)

    @classmethod
    def subscribe_to_uv_sync(cls):
        owner = object()
        bpy.msgbus.subscribe_rna(
            key=(bpy.types.ToolSettings, "use_uv_select_sync"),
            owner=owner,
            args=(),
            notify=cls.univ_uv_sync_rna_callback,
        )
        cls.sync_owner = owner

    @classmethod
    def subscribe_to_uv_mode(cls):
        owner = object()
        bpy.msgbus.subscribe_rna(
            key=(bpy.types.ToolSettings, "uv_select_mode"),
            owner=owner,
            args=(),
            notify=cls.univ_uv_sync_rna_callback,
        )
        cls.uv_mode_owner = owner

    @classmethod
    def subscribe(cls):
        cls.subscribe_to_uv_sync()
        cls.subscribe_to_uv_mode()

    @classmethod
    def unsubscribe(cls):
        if cls.sync_owner:
            bpy.msgbus.clear_by_owner(cls.sync_owner)
            cls.sync_owner = None

        if cls.uv_mode_owner:
            bpy.msgbus.clear_by_owner(cls.uv_mode_owner)
            cls.uv_mode_owner = None

    @staticmethod
    @bpy.app.handlers.persistent
    def univ_drawer_load_handler(_):
        DrawerSubscribeRNA.subscribe()

    @classmethod
    def register_handler(cls):
        cls.unregister_handler()
        bpy.app.handlers.load_post.append(cls.univ_drawer_load_handler)

    @classmethod
    def unregister_handler(cls):
        cls.unsubscribe()
        for handler in reversed(bpy.app.handlers.load_post):
            if handler.__name__ == cls.univ_drawer_load_handler.__name__:
                bpy.app.handlers.load_post.remove(handler)


if bpy.app.version >= (4, 2, 0):

    def has_crash_modal_running():
        """Built-in Blender modal operators cause crashes, so we stop drawing elements while they are being executed."""
        for window in bpy.context.window_manager.windows:
            for op in window.modal_operators:
                idname = op.bl_idname
                if not idname.startswith(("UV_OT_univ_", "WM_OT_sk_screencast_keys")):
                    if idname not in (
                        prop.idname for prop in prefs().excluded_operators_for_overlay
                    ):
                        return idname
        return None

else:

    def has_crash_modal_running():
        # In older versions, modal operators cannot be selectively excluded,
        # so any modal operator interrupts drawing.

        from .. import btypes
        from ctypes import cast, addressof, POINTER

        WM_HANDLER_TYPE_OP = 3
        handler_base: btypes.wmEventHandler
        handle: btypes.wmEventHandler_Op
        op: btypes.wmOperator
        for window in bpy.context.window_manager.windows:
            win = btypes.wmWindow.get_fields(window)
            for handler_base in win.modalhandlers:
                if handler_base.type == WM_HANDLER_TYPE_OP:
                    handle = cast(
                        addressof(handler_base), POINTER(btypes.wmEventHandler_Op)
                    ).contents
                    op = handle.op.contents
                    idname = op.idname.decode("utf-8", errors="replace")
                    if not idname.startswith(("UV_OT_univ_", "WM_OT_sk_screencast_keys")):
                        if idname not in (
                            prop.idname for prop in prefs().excluded_operators_for_overlay
                        ):
                            return idname
        return False


@bpy.app.handlers.persistent
def univ_drawer_update_tracker(_, deps):
    draw_objects_2d = Drawer2D.draw_objects
    draw_objects_3d = Drawer3D.draw_objects

    if not draw_objects_2d and not draw_objects_3d:
        return

    if bpy.context.mode != "EDIT_MESH":
        Drawer2D.dirt = True
        Drawer3D.dirt = True
        draw_objects_2d.clear()
        draw_objects_3d.clear()
        return

    from bpy.types import Object

    for update_obj in deps.updates:
        obj = update_obj.id
        if type(obj) == Object:
            Drawer2D.dirt = True
            Drawer3D.dirt = True
            obj_name = obj.name
            try:
                del draw_objects_2d[obj_name]
            except:  # noqa
                pass

            try:
                del draw_objects_3d[obj_name]
            except:  # noqa
                pass

            if not draw_objects_2d and not draw_objects_3d:
                return


def has_update_tracker():
    for update_handler in bpy.app.handlers.depsgraph_update_post:
        if update_handler.__name__ == univ_drawer_update_tracker.__name__:
            return True
    return False


def safe_remove_update_tracker():
    if univ_settings().overlay_2d_enable or univ_settings().overlay_3d_enable:
        return
    for update_handler in reversed(bpy.app.handlers.depsgraph_update_post):
        if update_handler.__name__ == univ_drawer_update_tracker.__name__:
            bpy.app.handlers.depsgraph_update_post.remove(update_handler)


class Drawer2D:
    draw_objects: dict[str, list[DrawCallSeams2D | DrawCallConstraints2D]] = {}
    drawers: list[type[DrawCallSeams2D | DrawCallConstraints2D | DrawCallPadding2D | DrawCallFlipped2D]] = []
    dirt = True
    handler = None
    sync = True
    frozen = False

    @classmethod
    def update_drawer_data(cls):
        drawers = []
        pref = prefs()
        if pref.overlay_2d_show_uv_constraints:
            drawers.append(DrawCallConstraints2D)

        if pref.overlay_2d_show_uv_edge_seam:
            drawers.append(DrawCallSeams2D)

        if pref.overlay_2d_show_uv_flipped_face:
            drawers.append(DrawCallFlipped2D)

        if pref.overlay_2d_show_uv_padding:
            drawers.append(DrawCallPadding2D)

        cls.dirt = True
        cls.draw_objects.clear()
        cls.drawers = drawers

    @classmethod
    def update(cls):
        if bpy.context.mode != "EDIT_MESH":
            cls.dirt = True
            return

        if cls.sync != bpy.context.tool_settings.use_uv_select_sync:
            cls.sync = not cls.sync
            cls.dirt = True
            cls.draw_objects.clear()

        draw_objects = cls.draw_objects
        if not draw_objects:
            cls.dirt = True

        if not cls.dirt:
            return

        if has_crash_modal_running():
            cls.dirt = True
            return

        aspect = utils.get_aspect_ratio()
        unique_objects_with_uv = [obj for obj in bpy.context.objects_in_mode_unique_data if obj.data.uv_layers]  # fmt: skip
        for obj in unique_objects_with_uv:
            obj_id = obj.name
            if obj_id not in draw_objects:
                umesh = UMesh(bmesh.from_edit_mesh(obj.data), obj)
                umesh.aspect = aspect

                draw_calls_seq = []
                for drawer in cls.drawers:
                    draw_call = drawer.init(umesh)
                    if draw_call:
                        draw_calls_seq.append(draw_call)

                draw_objects[obj_id] = draw_calls_seq

        # Delete extra objects after renaming
        if len(unique_objects_with_uv) != len(draw_objects):
            names = {obj.name for obj in unique_objects_with_uv}
            for draw_obj_key in draw_objects.copy():
                if draw_obj_key not in names:
                    del draw_objects[draw_obj_key]

        cls.dirt = False

    @staticmethod
    def univ_drawer_2d_callback():
        if bpy.context.area.ui_type == "UV":
            Drawer2D.update()

            for draw_calls_seq in Drawer2D.draw_objects.values():
                for draw_call in draw_calls_seq:
                    draw_call()

    @classmethod
    def register(cls):
        cls.unregister()
        if univ_settings().overlay_2d_enable:
            Drawer2D.update_drawer_data()
            cls.handler = bpy.types.SpaceImageEditor.draw_handler_add(
                cls.univ_drawer_2d_callback, (), "WINDOW", "POST_VIEW"
            )

            if not has_update_tracker():
                bpy.app.handlers.depsgraph_update_post.append(univ_drawer_update_tracker)

            cls.sync = bpy.context.tool_settings.use_uv_select_sync

    @classmethod
    def unregister(cls):
        if cls.handler:
            try:
                bpy.types.SpaceImageEditor.draw_handler_remove(cls.handler, "WINDOW")
            except Exception as e:
                print(e)

        safe_remove_update_tracker()

        cls.draw_objects.clear()
        cls.drawers.clear()

        cls.dirt = True
        cls.frozen = False
        cls.handler = None

    @staticmethod
    def append_handler_with_delay():
        try:
            from ..preferences import univ_settings

            if univ_settings().overlay_2d_enable:
                Drawer2D.register()
        except Exception as e:
            import traceback

            print("UniV: Failed to add a handler for Drawer2D system.", e)
            traceback.print_exc()

    @staticmethod
    def update_data(self, _context):
        if self.overlay_2d_enable:
            Drawer2D.register()
        else:
            Drawer2D.unregister()

    @classmethod
    def is_valid(cls):
        if cls.dirt:
            return

        if bpy.context.mode != "EDIT_MESH":
            return

        for obj in bpy.context.objects_in_mode_unique_data:
            if obj.data.uv_layers:
                assert id(obj) in cls.draw_objects
            else:
                assert id(obj) not in cls.draw_objects

    @classmethod
    @contextlib.contextmanager
    def freeze(cls):
        cls.frozen = True
        try:
            yield
        finally:
            cls.frozen = False


class Drawer3D:
    draw_objects: dict[str, list[DrawCall3D]] = {}
    drawers = []
    shaders_with_color = []
    mesh_extractors_with_batch = []
    dirt = True
    handler = None
    sync = True
    frozen = False
    uv_select_mode = ""

    prev_operators_size = 0
    first_operator_bl_idname = ""
    last_operator_bl_idname = ""

    @classmethod
    def update_drawer_data(cls):
        drawers = []
        shaders_with_color = []
        mesh_extractors_with_batch = []
        if True:  # if seam
            drawers.append(DrawerNonSyncSelectProcessing.draw_fn_2d)
            shaders_with_color.append(
                (
                    DrawerNonSyncSelectProcessing.get_shader(),
                    DrawerNonSyncSelectProcessing.get_color(),
                )
            )
            mesh_extractors_with_batch.append(
                (
                    mesh_extract.extract_non_sync_select_data,
                    DrawerNonSyncSelectProcessing.data_to_batch,
                )
            )

        cls.dirt = True
        cls.draw_objects.clear()
        cls.drawers = drawers
        cls.shaders_with_color = shaders_with_color
        cls.mesh_extractors_with_batch = mesh_extractors_with_batch
        cls.uv_select_mode = bpy.context.tool_settings.uv_select_mode

        # Clean update tracker data
        operators = bpy.context.window_manager.operators
        operators_size = len(operators)

        cls.prev_operators_size = operators_size
        if operators_size:
            cls.first_operator_bl_idname = operators[0].bl_idname
            if operators_size >= 2:
                cls.last_operator_bl_idname = operators[-1].bl_idname
            else:
                cls.last_operator_bl_idname = ""
        else:
            cls.first_operator_bl_idname = ""
            cls.last_operator_bl_idname = ""

    @classmethod
    def update(cls):
        if bpy.context.mode != "EDIT_MESH":
            cls.dirt = True
            return

        if cls.detect_update():
            # print('Update detected')
            cls.dirt = True
            cls.draw_objects.clear()

        if bpy.context.tool_settings.uv_select_mode != cls.uv_select_mode:
            if (
                bpy.context.tool_settings.uv_select_mode == "FACE"
                and cls.uv_select_mode == "ISLAND"
            ):
                cls.uv_select_mode = bpy.context.tool_settings.uv_select_mode
            else:
                cls.update_drawer_data()

        draw_objects = cls.draw_objects
        if not draw_objects:
            cls.dirt = True

        if has_crash_modal_running():
            cls.dirt = True
            return

        if not cls.dirt:
            return

        unique_objects_with_uv = [obj for obj in bpy.context.objects_in_mode_unique_data if obj.data.uv_layers]
        for obj in unique_objects_with_uv:
            obj_id = obj.name
            if obj_id not in draw_objects:
                umesh = UMesh(bmesh.from_edit_mesh(obj.data), obj)
                umesh.sync = False
                world_matrix = umesh.obj.matrix_world.copy()

                draw_calls_seq = []
                for drawer, (shader, color), (extract, to_batch) in zip(
                    cls.drawers, cls.shaders_with_color, cls.mesh_extractors_with_batch
                ):
                    data = extract(umesh)
                    draw_call = DrawCall3D(
                        drawer, shader, color, to_batch(data, shader), world_matrix
                    )
                    draw_calls_seq.append(draw_call)

                draw_objects[obj_id] = draw_calls_seq

        # Delete extra objects after renaming
        if len(unique_objects_with_uv) != len(draw_objects):
            names = {obj.name for obj in unique_objects_with_uv}
            for draw_obj_key in draw_objects.copy():
                if draw_obj_key not in names:
                    del draw_objects[draw_obj_key]

        cls.dirt = False
        from .. import utils

        utils.update_area_by_type("VIEW_3D")

    @classmethod
    def detect_update(cls):
        """Updates to uv selection in non-sync mode cannot be determined via update handlers, so operator history checks must be used."""
        operators = bpy.context.window_manager.operators
        operators_size = len(operators)

        if not cls.draw_objects or not operators_size:
            cls.prev_operators_size = operators_size
            if operators_size:
                cls.last_operator_bl_idname = operators[-1].bl_idname
                cls.first_operator_bl_idname = operators[0].bl_idname
            else:
                cls.last_operator_bl_idname = ""
                cls.first_operator_bl_idname = ""
            return False

        last_operator_bl_idname = operators[-1].bl_idname
        if cls.prev_operators_size != operators_size:
            cls.prev_operators_size = operators_size
            # Skip non-uv select operators
            if (
                not last_operator_bl_idname.startswith("UV_OT")
                or last_operator_bl_idname.startswith("UV_OT_univ_")
                or "select" not in last_operator_bl_idname
            ):
                # NOTE: Control update UniV operators manually
                cls.last_operator_bl_idname = last_operator_bl_idname
                if operators_size == 1:
                    cls.first_operator_bl_idname = ""
                return False
            return True

        if operators_size == 1:
            if cls.last_operator_bl_idname != last_operator_bl_idname:
                cls.last_operator_bl_idname = last_operator_bl_idname
                return True

        else:
            first_operator_bl_idname = operators[0].bl_idname
            if (
                cls.last_operator_bl_idname != last_operator_bl_idname
                and cls.first_operator_bl_idname != first_operator_bl_idname
            ):
                cls.last_operator_bl_idname = last_operator_bl_idname
                cls.first_operator_bl_idname = first_operator_bl_idname
                return True
        return False

    @staticmethod
    def univ_drawer_3d_callback():
        ctx = bpy.context
        if ctx.tool_settings.use_uv_select_sync:
            Drawer3D.dirt = True
            Drawer3D.draw_objects.clear()
            return

        if not any(
            area.ui_type == "UV" for win in ctx.window_manager.windows for area in win.screen.areas
        ):
            Drawer3D.dirt = True
            Drawer3D.draw_objects.clear()
            return

        if not ctx.space_data.overlay.show_overlays:
            return

        Drawer3D.update()

        for draw_calls_seq in Drawer3D.draw_objects.values():
            for draw_call in draw_calls_seq:
                draw_call()

    @classmethod
    def register(cls):
        cls.unregister()
        if univ_settings().overlay_3d_enable:
            cls.sync = bpy.context.tool_settings.use_uv_select_sync
            cls.uv_select_mode = bpy.context.tool_settings.uv_select_mode
            Drawer3D.update_drawer_data()
            cls.handler = bpy.types.SpaceView3D.draw_handler_add(
                cls.univ_drawer_3d_callback, (), "WINDOW", "POST_VIEW"
            )

            if not has_update_tracker():
                bpy.app.handlers.depsgraph_update_post.append(univ_drawer_update_tracker)

    @classmethod
    def unregister(cls):
        if cls.handler:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(cls.handler, "WINDOW")
            except Exception as e:
                print(e)

        safe_remove_update_tracker()

        cls.draw_objects.clear()
        cls.mesh_extractors_with_batch.clear()
        cls.shaders_with_color.clear()
        cls.drawers.clear()

        cls.dirt = True
        cls.frozen = False
        cls.handler = None
        cls.uv_select_mode = ""

    @staticmethod
    def append_handler_with_delay():
        try:
            from ..preferences import univ_settings

            if univ_settings().overlay_3d_enable:
                Drawer3D.register()
        except Exception as e:
            import traceback

            print("UniV: Failed to add a handler for Drawer2D system.", e)
            traceback.print_exc()

    @staticmethod
    def update_data(self, _context):
        if self.overlay_3d_enable:
            Drawer3D.register()
        else:
            Drawer3D.unregister()

    @classmethod
    @contextlib.contextmanager
    def freeze(cls):
        cls.frozen = True
        try:
            yield
        finally:
            cls.frozen = False
