# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


import bpy
import gpu
import math
import bmesh
import contextlib

from mathutils import Vector
from gpu_extras.batch import batch_for_shader

from . import shaders
from . import mesh_extract
from .. import fastapi
from .text import TextDraw
from .. import utils  # noqa
from ..utypes import UMesh
from ..preferences import univ_settings, prefs
from .lines import LinesDrawSimple, LinesDrawSimple3D, DotLinesDrawSimple, SegmentsDrawSimple


class DrawerNonSyncSelect3D:

    def __init__(self, batch_verts, batch_edges, batch_faces, world_matrix):
        self.batch_points = batch_verts
        self.batch_lines = batch_edges
        self.batch_faces = batch_faces

        self.world_matrix = world_matrix

        self.points_shader = shaders.POINT_UNIFORM_COLOR_3D
        self.lines_shader = shaders.POLYLINE_UNIFORM_COLOR_3D
        self.tris_shader = shaders.FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT

        # NOTE: Faces color stored in shader.
        self.verts_color = univ_settings().overlay_3d_uv_vert_color
        self.lines_color = univ_settings().overlay_3d_uv_edge_color

    def __call__(self):
        shaders.blend_set_alpha()
        view_3d_theme = bpy.context.preferences.themes[0].view_3d

        if self.batch_faces:
            gpu.state.depth_test_set("ALWAYS" if univ_settings().overlay_toggle_xray else "LESS")  # Enable deps-test.
            gpu.state.depth_mask_set(True)  # Write in depth-buffer.

            self.tris_shader.bind()
            rv3d = bpy.context.region_data
            mvp = rv3d.perspective_matrix @ self.world_matrix
            self.tris_shader.uniform_float("mvp", mvp)

            normal_matrix = self.world_matrix.to_3x3().inverted_safe().transposed()
            self.tris_shader.uniform_float("normal_matrix", normal_matrix)

            view_dir = rv3d.view_rotation @ Vector((0.0, 0.0, 1.0))
            self.tris_shader.uniform_float("light_dir", view_dir)

            self.batch_faces.draw(self.tris_shader)

            gpu.state.depth_test_set("ALWAYS")  # Enable deps-test
            gpu.state.depth_mask_set(True)

        if self.batch_points:
            shaders.set_point_size(view_3d_theme.vertex_size + 1.0)

            self.points_shader.bind()
            self.points_shader.uniform_float("color", self.verts_color)
            rv3d = bpy.context.region_data

            with gpu.matrix.push_pop():
                gpu.matrix.load_projection_matrix(rv3d.window_matrix)
                gpu.matrix.load_matrix(rv3d.view_matrix @ self.world_matrix)
                self.batch_points.draw(self.points_shader)

            shaders.set_point_size(1)

        if self.batch_lines:
            line_width = getattr(view_3d_theme, "line_width", 1.0) + 1.0
            shaders.set_line_width(line_width)

            self.lines_shader.bind()
            self.lines_shader.uniform_float("color", self.lines_color)
            try:
                shaders.set_line_width_vk(self.lines_shader, line_width)
            except:  # noqa
                pass
            rv3d = bpy.context.region_data

            with gpu.matrix.push_pop():
                gpu.matrix.load_projection_matrix(rv3d.window_matrix)
                gpu.matrix.load_matrix(rv3d.view_matrix @ self.world_matrix)
                self.batch_lines.draw(self.lines_shader)

            shaders.set_line_width(1)

        shaders.blend_set_none()

    @classmethod
    def init(cls, umesh):
        if fastapi.FastAPI.lib:
            verts, lines_, tris = fastapi.ExtractData.extract_non_sync_select_3d_data(umesh)
        else:
            verts, lines_, tris = mesh_extract.extract_non_sync_select_data(umesh)

        verts_batch = None
        lines_batch = None
        tris_batch = None

        if len(verts):
            points_shader = shaders.POINT_UNIFORM_COLOR_3D
            verts_batch = batch_for_shader(points_shader, "POINTS", {"pos": verts})
        if len(lines_):
            lines_shader = shaders.POLYLINE_UNIFORM_COLOR_3D
            lines_batch = batch_for_shader(lines_shader, "LINES", {"pos": lines_})
        if len(tris):
            if prefs().overlay_3d_uv_face_color[3] >= 0.01:
                tris_shader = shaders.FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT
                tris_batch = batch_for_shader(tris_shader, "TRIS", {"pos": tris})

        if any((verts_batch, lines_batch, tris_batch)):
            return cls(verts_batch, lines_batch, tris_batch, umesh.obj.matrix_world.copy())
        return None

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
        self.shader = shaders.FLIPPED_FACE_UV
        # NOTE: The original `color` block is referenced directly,
        #  so color changes are reflected automatically without requiring an explicit `update` call.
        self.batch = batch

    def __call__(self):
        shaders.blend_set_alpha()
        # shaders.depth_test_set_less()

        self.shader.bind()
        self.shader.uniform_float("viewProjectionMatrix", gpu.matrix.get_projection_matrix())
        self.batch.draw(self.shader)

        # shaders.depth_test_set_none()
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

        batch_tris = batch_for_shader(shaders.FLIPPED_FACE_UV, "TRIS", {"pos": tris})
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
        pad = utils.get_pad() / 2.0 if prefs().overlay_2d_is_half_padding else utils.get_pad()
        if fastapi.FastAPI.lib:
            try:
                tris, lines_ = fastapi.ExtractData.extract_padding_2d_data(umesh, pad)
            except OSError:
                tris, lines_ = mesh_extract.padding.Padding2D.extract_data(umesh, pad)
        else:
            tris, lines_ = mesh_extract.padding.Padding2D.extract_data(umesh, pad)

        if not len(tris):
            return None

        batch_tris = batch_for_shader(shaders.UNIFORM_COLOR_2D, "TRIS", {"pos": tris})
        if len(lines_):
            batch_lines = batch_for_shader(shaders.POLYLINE_UNIFORM_COLOR_2D, "LINES", {"pos": lines_})
        else:
            batch_lines = None

        return cls(batch_tris, batch_lines)


class DrawCallStretchArea2D:
    def __init__(self, batch: gpu.types.GPUBatch, total_3d_area, total_uv_area):
        self.shader = shaders.STRETCH_AREA_UV
        self.batch = batch
        self.total_3d_area = total_3d_area
        self.total_uv_area = total_uv_area

    def __call__(self):
        shaders.blend_set_alpha()
        # shaders.depth_test_set_less()

        self.shader.bind()
        self.shader.uniform_float("total_area_ratio", Drawer2D.total_stretch_area_ratio)
        self.shader.uniform_float("viewProjectionMatrix", gpu.matrix.get_projection_matrix())
        self.batch.draw(self.shader)

        # shaders.depth_test_set_none()
        shaders.blend_set_none()

    @classmethod
    def init(cls, umesh: UMesh) -> "DrawCallStretchArea2D | None":
        if fastapi.FastAPI.lib:
            try:
                vertices, indices, area_aspect_ratio, total_3d_area, total_uv_area = fastapi.ExtractData.extract_data_stretch_area_2d(umesh)  # fmt: skip
            except OSError:
                # TODO: BLI_memarena_new handles mutexes incorrectly on the first call in Blender 5.0 and earlier.
                #  This needs to be fixed, or a custom arena implementation should be created.
                vertices, indices, area_aspect_ratio, total_3d_area, total_uv_area = cls.extract_data(umesh)
        else:
            vertices, indices, area_aspect_ratio, total_3d_area, total_uv_area = cls.extract_data(umesh)

        if not len(vertices):
            return None

        shader = shaders.STRETCH_AREA_UV
        batch_tris = batch_for_shader(shader, 'TRIS', {"pos": vertices, "area_aspect_ratio": area_aspect_ratio}, indices=indices)

        return cls(batch_tris, total_3d_area, total_uv_area)


    @classmethod
    def extract_data(cls, umesh: "utypes.UMesh"):  # noqa
        FLT_EPSILON = 1.192092896e-07

        if prefs().overlay_2d_show_uv_flipped_face:
            polyfill_beautify_2d = utils.polyfill_beautify_2d
        else:
            from mathutils.geometry import tessellate_polygon
            polyfill_beautify_2d = lambda coords_: tessellate_polygon([coords_])

        from ..utils import calc_signed_area_uv_from_points_unnormalized

        all_coords_r: list[Vector] = []
        indices_r: list[list[int]] = []
        aspect_ratio_r: list[float] = []

        total_3d_area_r = 0.0
        total_uv_area_r = 0.0

        scale = umesh.check_uniform_scale()
        if not scale:
            scale = Vector((1.0, 1.0, 1.0))
        calc_face_area = utils.calc_faces_area_scaled_fn(scale)

        offset = 0
        uv = umesh.uv
        for f in utils.calc_visible_uv_faces_iter(umesh):

            coords_uv = [crn[uv].uv for crn in f.loops]
            all_coords_r.extend(coords_uv)
            coords_size = len(coords_uv)

            area_uv = abs(calc_signed_area_uv_from_points_unnormalized(coords_uv))
            area_3d = calc_face_area(f)
            total_3d_area_r += area_3d
            total_uv_area_r += area_uv

            if area_uv > FLT_EPSILON and area_3d > FLT_EPSILON:
                aspect_ratio = area_uv / area_3d
            else:
                aspect_ratio = 0.0
            aspect_ratio_r.extend([aspect_ratio, ] * coords_size)

            for a, b, c in polyfill_beautify_2d(coords_uv):
                indices_r.append([a + offset, b + offset, c + offset] )
            offset += coords_size

        return all_coords_r, indices_r, aspect_ratio_r, total_3d_area_r, total_uv_area_r

class DrawCallStretchAngle2D:
    def __init__(self, batch: gpu.types.GPUBatch):
        self.shader = shaders.STRETCH_ANGLE_UV
        self.batch = batch

    def __call__(self):
        aspect = 1.0
        space_data = bpy.context.area.spaces.active
        if space_data and space_data.image:
            image_width, image_height = space_data.image.size
            if image_height:
                aspect = image_width / image_height

        shaders.blend_set_alpha()

        self.shader.bind()
        self.shader.uniform_float("aspect", aspect)
        self.shader.uniform_float("viewProjectionMatrix", gpu.matrix.get_projection_matrix())
        self.batch.draw(self.shader)

        shaders.blend_set_none()

    @classmethod
    def init(cls, umesh: UMesh) -> "DrawCallStretchAngle2D | None":
        if fastapi.FastAPI.lib:
            vertices, indices, angles_uv, angles_3d = fastapi.ExtractData.extract_data_stretch_angle_2d(umesh)  # fmt: skip
            # try:
            # except OSError:
            #     # TODO: BLI_memarena_new handles mutexes incorrectly on the first call in Blender 5.0 and earlier.
            #     #  This needs to be fixed, or a custom arena implementation should be created.
            #     vertices, indices, angles_uv, angles_3d = cls.extract_data(umesh)
        else:
            vertices, indices, angles_uv, angles_3d = cls.extract_data(umesh)


        if not len(vertices):
            return None

        shader = shaders.STRETCH_ANGLE_UV
        batch_tris = batch_for_shader(shader, 'TRIS', {"pos": vertices, "angles_uv": angles_uv, "angles_3d": angles_3d}, indices=indices)

        return cls(batch_tris)

    @classmethod
    def extract_data(cls, umesh: "utypes.UMesh"):  # noqa
        if prefs().overlay_2d_show_uv_flipped_face:
            polyfill_beautify_2d = utils.polyfill_beautify_2d
        else:
            from mathutils.geometry import tessellate_polygon
            polyfill_beautify_2d = lambda coords_: tessellate_polygon([coords_])

        all_coords_r: list[Vector] = []
        indices_r: list[list[int]] = []

        face_sizes = []
        coords_size = 0
        offset = 0
        uv = umesh.uv

        scale = umesh.check_uniform_scale()
        if not scale:
            scale = Vector((1.0, 1.0, 1.0))

        vectors_uv = []
        angles_3d = []
        for f in utils.calc_visible_uv_faces_iter(umesh):
            prev_crn = f.loops[-1]

            # Store last vectors, for 10% speedup for quads (for tris better).
            last_uv_co = prev_crn[uv].uv
            next_crn = prev_crn.link_loop_next
            last_uv_vec = (last_uv_co - next_crn[uv].uv).to_tuple()
            last_3d_vec = (prev_crn.vert.co - next_crn.vert.co)
            last_3d_vec *= scale

            prev_uv_vec = last_uv_vec
            prev_3d_vec = last_3d_vec
            coords_uv = []
            for crn in f.loops:
                if crn != prev_crn:
                    uv_co = crn[uv].uv
                    coords_uv.append(uv_co)

                    next_crn = crn.link_loop_next
                    curr_uv_vec = (uv_co - next_crn[uv].uv).to_tuple()
                    curr_3d_vec = (crn.vert.co - next_crn.vert.co)
                    curr_3d_vec *= scale
                else:
                    coords_uv.append(last_uv_co)
                    curr_uv_vec = last_uv_vec
                    curr_3d_vec = last_3d_vec

                # Send UVs to the shader and let it compute the aspect corrected angle.
                vectors_uv.append(curr_uv_vec)
                vectors_uv.append(prev_uv_vec)
                # Compute 3D angle here. */
                angles_3d.append(curr_3d_vec.angle(prev_3d_vec, 0.0))

                prev_uv_vec = curr_uv_vec
                prev_3d_vec = curr_3d_vec


            all_coords_r.extend(coords_uv)
            face_sizes.append(coords_size)  # Not included.
            coords_size = len(coords_uv)

            for a, b, c in polyfill_beautify_2d(coords_uv):
                indices_r.append([a + offset, b + offset, c + offset] )
            offset += coords_size

        if all_coords_r:
            import numpy as np
            np_vectors_uv = np.array(vectors_uv, dtype=np.float32)

            x = np_vectors_uv[:, 0, None]
            y = np_vectors_uv[:, 1, None]
            np_angles_uv = np.atan2(y, x)
            np_angles_uv = np_angles_uv.reshape(-1, 2)
        else:
            np_angles_uv = []

        return all_coords_r, indices_r, np_angles_uv, angles_3d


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
    draw_objects: dict[str, list[DrawCallSeams2D | DrawCallConstraints2D | DrawCallPadding2D | DrawCallFlipped2D | DrawCallStretchArea2D]] = {}
    drawers: list[type[DrawCallSeams2D | DrawCallConstraints2D | DrawCallPadding2D | DrawCallFlipped2D | DrawCallStretchArea2D]] = []
    dirt = True
    handler = None
    sync = True
    frozen = False

    # Vars for shader.
    total_stretch_area_ratio = 0.0

    @classmethod
    def update_drawer_data(cls):
        drawers = []
        pref = prefs()
        if pref.overlay_2d_show_uv_stretch == "AREA":
            drawers.append(DrawCallStretchArea2D)
        elif pref.overlay_2d_show_uv_stretch == "ANGLE":
            drawers.append(DrawCallStretchAngle2D)
        else:
            if pref.overlay_2d_show_uv_flipped_face:
                drawers.append(DrawCallFlipped2D)


        if pref.overlay_2d_show_uv_constraints:
            drawers.append(DrawCallConstraints2D)

        if pref.overlay_2d_show_uv_edge_seam:
            drawers.append(DrawCallSeams2D)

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
        elem_mode = utils.get_select_mode_mesh if utils.sync() else utils.get_select_mode_uv()

        unique_objects_with_uv = [obj for obj in bpy.context.objects_in_mode_unique_data if obj.data.uv_layers]  # fmt: skip
        for obj in unique_objects_with_uv:
            obj_id = obj.name
            if obj_id not in draw_objects:
                umesh = UMesh(bmesh.from_edit_mesh(obj.data), obj, elem_mode=elem_mode)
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

        # Update `total_stretch_area_ratio`.
        if prefs().overlay_2d_show_uv_stretch == "AREA":
            global_total_uv_face_areas = 0.0
            global_total_3d_face_areas = 0.0

            for drawers in draw_objects.values():
                for draw_call_obj in drawers:
                    if type(draw_call_obj) == DrawCallStretchArea2D:
                        global_total_uv_face_areas += draw_call_obj.total_uv_area
                        global_total_3d_face_areas += draw_call_obj.total_3d_area
                        break

            FLT_EPSILON = 1.192092896e-07
            if global_total_uv_face_areas > FLT_EPSILON and global_total_3d_face_areas > FLT_EPSILON:
                cls.total_stretch_area_ratio = global_total_uv_face_areas / global_total_3d_face_areas
            else:
                cls.total_stretch_area_ratio = 0.0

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
    draw_objects: dict[str, list[DrawerNonSyncSelect3D]] = {}
    drawers: list = []
    dirt: bool = True
    handler = None
    sync: bool = True
    frozen: bool = False

    uv_select_mode = ""

    prev_operators_size = 0
    first_operator_bl_idname = ""
    last_operator_bl_idname = ""

    @classmethod
    def update_drawer_data(cls):
        drawers = []

        if True:
            drawers.append(DrawerNonSyncSelect3D)

        cls.dirt = True
        cls.draw_objects.clear()
        cls.drawers = drawers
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
            if (bpy.app.version < (5, 0, 0)
                and bpy.context.tool_settings.uv_select_mode == "FACE"
                and cls.uv_select_mode == "ISLAND"):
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

        global utils  # noqa
        elem_mode = utils.get_select_mode_mesh() if False else utils.get_select_mode_uv()

        unique_objects_with_uv = [obj for obj in bpy.context.objects_in_mode_unique_data if obj.data.uv_layers]
        for obj in unique_objects_with_uv:
            obj_id = obj.name
            if obj_id not in draw_objects:
                umesh = UMesh(bmesh.from_edit_mesh(obj.data), obj, elem_mode=elem_mode)
                umesh.sync = False

                draw_calls_seq = []
                for drawer in cls.drawers:
                    draw_obj = drawer.init(umesh)
                    if draw_obj:
                        draw_calls_seq.append(draw_obj)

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
        """ NOTE: Updates to uv selection in non-sync mode cannot be determined via update handlers,
        so operator history checks must be used."""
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
                or not ("select" in last_operator_bl_idname
                or "UV_OT_shortest_path_pick" == last_operator_bl_idname)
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

        if not any(area.ui_type == "UV"
                   for win in ctx.window_manager.windows
                   for area in win.screen.areas):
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
