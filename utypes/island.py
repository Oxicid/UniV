# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy  # noqa
import bmesh
import math
import mathutils
import typing
import ctypes
import itertools
import numpy as np
import contextlib
from collections import defaultdict

from mathutils import Vector, Matrix
from mathutils.geometry import intersect_tri_tri_2d as isect_tris_2d
from mathutils.geometry import area_tri

from bmesh.types import BMFace, BMLoop

from ctypes import byref
from .. import utils
from ..utils import umath
from . import umesh as _umesh
from . import BBox

USE_GENERIC_UV_SYNC = hasattr(bmesh.types.BMesh, "uv_select_sync_valid")


class SaveTransform:
    def __init__(self, island: "AdvIsland | Islands", flip_if_needed=False):
        self.island = island
        self.old_crn_pos: list[Vector | float] = []  # need for mix co
        self.is_full_selected = False
        self.target_crn: BMLoop | None = None
        self.old_coords: list[Vector] = [Vector((0, 0)), Vector((0, 0))]
        self.rotate = True
        self.is_flipped_to_preserve_flip = False

        if isinstance(island, Islands):
            # Used for Unwrap 3D
            if flip_if_needed:
                if island.should_flip_after_unwrap():
                    self.is_flipped_to_preserve_flip = True
                    island.scale_simple(Vector((-1.0, 1.0)))

            self.target_subisland = max((i for i in self.island), key=lambda i: i.bbox.area)
            self.calc_target_rotate_corner()
            self.bbox = self.target_subisland.bbox
        else:
            if flip_if_needed:
                if island.should_flip_after_unwrap():
                    self.is_flipped_to_preserve_flip = True
                    island.scale_simple(Vector((-1.0, 1.0)))
            self.calc_target_rotate_corner()
            self.bbox = self.island.calc_bbox()

    def calc_target_rotate_corner(self):
        uv = self.island.umesh.uv
        if isinstance(self.island, Islands):
            corners = []
            pinned_corners = []
            for isl in self.island:
                corners_, pinned_corners_ = self.calc_static_corners(isl, uv)
                corners.extend(corners_)
                pinned_corners.extend(pinned_corners_)
        else:
            corners, pinned_corners = self.calc_static_corners(self.island, uv)

        if corners or pinned_corners:
            # Based on the static corners, we determine whether to rotate and scale the island.
            # If there are at least two non-overlapping corners, we don't do anything.
            corners_iter = itertools.chain(corners, pinned_corners)
            co = next(corners_iter)[uv].uv
            for crn_ in corners_iter:
                if co != crn_[uv].uv:
                    self.rotate = False
                    break
            if self.rotate:
                max_length = -1.0
                max_length_crn = None
                for crn_ in itertools.chain(corners, pinned_corners):
                    new_length = (crn_[uv].uv - crn_.link_loop_next[uv].uv).length_squared
                    if max_length < new_length:
                        max_length = new_length
                        max_length_crn = crn_

                self.target_crn = max_length_crn  # TODO: Get neutral stretched corner
                self.old_coords = [
                    max_length_crn[uv].uv.copy(),
                    max_length_crn.link_loop_next[uv].uv.copy(),
                ]

        else:
            self.is_full_selected = True
            if isinstance(self.island, Islands):
                max_uv_area_face = self.target_subisland.calc_max_uv_area_face()
            else:
                max_uv_area_face = self.island.calc_max_uv_area_face()

            max_length_crn = utils.calc_max_length_uv_crn_for_save_transform(
                max_uv_area_face.loops, uv
            )
            max_length_crn[uv].pin_uv = True
            self.target_crn = max_length_crn
            self.old_coords = [
                max_length_crn[uv].uv.copy(),
                max_length_crn.link_loop_next[uv].uv.copy(),
            ]

    @staticmethod
    def calc_static_corners(island, uv) -> tuple[list[BMLoop], list[BMLoop]]:
        corners = []
        pinned_corners = []
        vert_select_get = utils.get_vert_select_simple_func(island.umesh)

        if island.umesh.sync:
            if island.umesh.elem_mode == "FACE":
                face_select_get = utils.face_select_get_func(island.umesh)
                for f in island:
                    if face_select_get(f):
                        for crn in f.loops:
                            if crn[uv].pin_uv:
                                pinned_corners.append(crn)
                    else:
                        for crn in f.loops:
                            crn_uv = crn[uv]
                            if crn_uv.pin_uv:
                                pinned_corners.append(crn)
                            else:
                                # crn_uv.pin_uv = True
                                corners.append(crn)
            elif island.umesh.elem_mode == "EDGE":
                edge_select_get = utils.get_edge_select_simple_func(island.umesh)
                for f in island:
                    for crn in f.loops:
                        if not edge_select_get(crn):
                            corners.append(crn)
                        elif crn[uv].pin_uv:
                            pinned_corners.append(crn)

            else:  # VERTS
                for f in island:
                    for crn in f.loops:
                        if not vert_select_get(crn):
                            corners.append(crn)
                        elif crn[uv].pin_uv:
                            pinned_corners.append(crn)
        else:
            for f in island:
                for crn in f.loops:
                    if not vert_select_get(crn):
                        corners.append(crn)
                    elif crn[uv].pin_uv:
                        pinned_corners.append(crn)

        return corners, pinned_corners

    def inplace(self, flip_if_needed=True):
        if not self.rotate:
            if flip_if_needed and self.is_flipped_to_preserve_flip:
                self.island.scale_simple(Vector((-1.0, 1.0)))
            return
        uv = self.island.umesh.uv

        # PyCharm moment...
        target_crn = self.target_crn
        if isinstance(self.target_crn, BMLoop):
            crn_co = target_crn[uv].uv
            crn_next_co = target_crn.link_loop_next[uv].uv
        else:
            crn_co = Vector((0.0, 0.0))
            crn_next_co = Vector((0.0, 0.0))

        old_dir = self.old_coords[0] - self.old_coords[1]
        new_dir = crn_co - crn_next_co

        def set_texel():
            self.island.calc_area_uv()
            self.island.calc_area_3d(scale=self.island.umesh.value)
            from ..preferences import univ_settings

            texel = univ_settings().texel_density
            texture_size = (int(univ_settings().size_x) + int(univ_settings().size_y)) / 2
            status = self.island.set_texel(texel, texture_size)
            if status is None:  # noqa
                # zero_area_islands.append(isl)  # TODO: Add report callback
                pass

        if self.bbox.max_length < 2e-05:  # Small and zero area island protection
            new_bbox = self.island.calc_bbox()
            pivot = new_bbox.center
            if new_bbox.max_length != 0:
                self.island.rotate(old_dir.angle_signed(new_dir, 0), pivot)
                if hasattr(self.island, "calc_area_uv"):
                    set_texel()
                else:
                    scale = 0.15 / new_bbox.max_length
                    self.island.scale(Vector((scale, scale)), pivot)

            # TODO: Optimize when implement simple scale_with_set_position
            self.island.set_position(self.bbox.center, pivot)
        else:  # TODO: Fix large islands
            angle = old_dir.angle_signed(new_dir, 0)
            if angle:
                self.island.rotate(-angle, pivot=self.target_crn[uv].uv)
            new_bbox = self.island.calc_bbox()

            old_center = self.bbox.center
            new_center = new_bbox.center

            if self.bbox.width > self.bbox.height:
                if new_bbox.width:
                    scale = self.bbox.width / new_bbox.width
                    self.island.scale(Vector((scale, scale)), new_bbox.center)
                else:
                    set_texel()
            else:
                if new_bbox.height:
                    scale = self.bbox.height / new_bbox.height
                    self.island.scale(Vector((scale, scale)), new_bbox.center)
                else:
                    set_texel()
            self.island.set_position(old_center, new_center)

        if self.is_full_selected:
            self.target_crn[uv].pin_uv = False

        if flip_if_needed and self.is_flipped_to_preserve_flip:
            self.island.scale_simple(Vector((-1.0, 1.0)))

    def inplace_mesh_island(self, flip_if_needed=True):
        if not self.rotate:
            if flip_if_needed and self.is_flipped_to_preserve_flip:
                self.island.scale_simple(Vector((-1.0, 1.0)))
            return
        uv = self.island.umesh.uv

        # PyCharm moment...
        target_crn = self.target_crn
        if isinstance(self.target_crn, BMLoop):
            crn_co = target_crn[uv].uv
            crn_next_co = target_crn.link_loop_next[uv].uv
        else:
            crn_co = Vector((0.0, 0.0))
            crn_next_co = Vector((0.0, 0.0))

        old_dir = self.old_coords[0] - self.old_coords[1]
        new_dir = crn_co - crn_next_co

        def set_texel():
            self.island.calc_area_uv()
            self.island.calc_area_3d(scale=self.island.umesh.value)
            from ..preferences import univ_settings

            texel = univ_settings().texel_density
            texture_size = (int(univ_settings().size_x) + int(univ_settings().size_y)) / 2
            union_islands = UnionIslands(self.island.islands)
            union_islands.set_texel(texel, texture_size)

        if self.bbox.max_length < 2e-05:  # Small and zero area island protection
            new_bbox = self.target_subisland.calc_bbox()
            pivot = new_bbox.center
            if new_bbox.max_length != 0:
                self.island.rotate(old_dir.angle_signed(new_dir, 0), pivot)
                set_texel()
            self.island.set_position(self.bbox.center, pivot)
        else:
            angle = old_dir.angle_signed(new_dir, 0)
            if angle:
                self.island.rotate(-angle, pivot=self.target_crn[uv].uv)
            new_bbox = self.target_subisland.calc_bbox()

            old_center = self.bbox.center
            new_center = new_bbox.center

            if self.bbox.width > self.bbox.height:
                if new_bbox.width:
                    scale = self.bbox.width / new_bbox.width
                    self.island.scale(Vector((scale, scale)), new_bbox.center)
                else:
                    set_texel()
            else:
                if new_bbox.height:
                    scale = self.bbox.height / new_bbox.height
                    self.island.scale(Vector((scale, scale)), new_bbox.center)
                else:
                    set_texel()
            self.island.set_position(old_center, new_center)

        if self.is_full_selected:
            self.target_crn[uv].pin_uv = False

        if flip_if_needed and self.is_flipped_to_preserve_flip:
            self.island.scale_simple(Vector((-1.0, 1.0)))

    def save_coords(self, mix: float):
        if mix == 1.0:
            return
        uv = self.island.umesh.uv
        self.old_crn_pos = [crn[uv].uv.copy() for f in self.island for crn in f.loops]

    def apply_saved_coords(self, mix, flip_if_needed=False):
        uv = self.island.umesh.uv
        corners = (crn[uv].uv for f in self.island for crn in f.loops)

        if mix == 1:
            if flip_if_needed and self.is_flipped_to_preserve_flip:
                self.island.scale_simple(Vector((-1.0, 1.0)))
            return
        if mix == 0:
            for crn_uv, old_co in zip(corners, self.old_crn_pos):
                crn_uv.xy = old_co
        else:
            for crn_uv, old_co in zip(corners, self.old_crn_pos):
                crn_uv[:] = old_co.lerp(crn_uv, mix)

        if flip_if_needed and self.is_flipped_to_preserve_flip:
            self.island.scale_simple(Vector((-1.0, 1.0)))


class AdvIsland:
    def __init__(
        self,
        faces: list[BMFace],
        umesh: _umesh.UMesh | None = None,
    ):
        self.faces: list[BMFace] = faces
        self.umesh: _umesh.UMesh = umesh
        self.value: float | int | Vector = -1  # value for different purposes

        self.tris: list[tuple[BMLoop, BMLoop, BMLoop]] = []
        self.flat_unique_uv_coords: list[Vector] = []
        self.uv_coord_triplet_from_tris: list[tuple[Vector, Vector, Vector]] = []  # rename to flat_uv_coords
        self.flat_3d_coords: list[Vector] | list[tuple[Vector, Vector, Vector]] = []
        self.is_flat_3d_coords_scaled: bool = False

        self.weights: list[float] | np.ndarray = []
        # self.custom_value_2: int | float | Vector = -1
        self.convex_coords = []
        self._bbox: BBox | None = None
        self.tag = True
        self.select_state = None
        self.area_3d: float = -1.0
        self.area_uv: float = -1.0
        self.sequence = []

    def move(self, delta: Vector) -> bool:
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert (isinstance(self.faces, list))

            c_delta = btypes.vec2f()
            c_delta.x = delta.x
            c_delta.y = delta.y

            return fastapi.FastAPI.lib.PyAdvIsland_move(self.faces, byref(self.umesh.c_umesh), c_delta)

        if umath.vec_isclose_to_zero(delta):
            return False

        uv = self.umesh.uv
        for face in self.faces:
            for crn in face.loops:
                crn[uv].uv += delta
        return True

    def set_position(self, to: Vector, _from: Vector = None):
        if _from is None:
            _from = self.bbox.min
        return self.move(to - _from)

    def scale(self, scale: Vector, pivot: Vector) -> bool:
        """Scale a list of faces by pivot"""
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            c_scale = btypes.vec2f()
            c_scale.x = scale.x
            c_scale.y = scale.y

            c_pivot = btypes.vec2f()
            c_pivot.x = pivot.x
            c_pivot.y = pivot.y

            return fastapi.FastAPI.lib.PyAdvIsland_scale(self.faces, byref(self.umesh.c_umesh), c_scale, c_pivot)

        if umath.vec_isclose_to_uniform(scale):
            return False
        diff = pivot - pivot * scale

        uv = self.umesh.uv
        for face in self.faces:
            for crn in face.loops:
                crn_co = crn[uv].uv
                crn_co *= scale
                crn_co += diff
        return True

    def scale_with_move(self, scale: Vector, delta: Vector, pivot: Vector) -> bool:
        """Scale a list of faces by pivot"""
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)

            c_scale = btypes.vec2f()
            c_scale.x = scale.x
            c_scale.y = scale.y

            c_delta = btypes.vec2f()
            c_delta.x = delta.x
            c_delta.y = delta.y

            c_pivot = btypes.vec2f()
            c_pivot.x = pivot.x
            c_pivot.y = pivot.y

            return fastapi.FastAPI.lib.PyAdvIsland_scale_with_move(
                self.faces, byref(self.umesh.c_umesh), c_scale, c_delta, c_pivot)

        if umath.vec_isclose_to_uniform(scale) and umath.vec_isclose_to_zero(delta):
            return False
        diff = pivot - pivot * scale
        diff += delta

        uv = self.umesh.uv
        for face in self.faces:
            for crn in face.loops:
                crn_co = crn[uv].uv
                crn_co *= scale
                crn_co += diff
        return True

    def scale_simple(self, scale: Vector) -> bool:
        """Scale a list of faces by world center"""
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)

            c_scale = btypes.vec2f()
            c_scale.x = scale.x
            c_scale.y = scale.y

            return fastapi.FastAPI.lib.PyAdvIsland_scale_simple(self.faces, byref(self.umesh.c_umesh), c_scale)

        if umath.vec_isclose_to_uniform(scale):
            return False

        uv = self.umesh.uv
        for face in self.faces:
            for crn in face.loops:
                crn[uv].uv *= scale
        return True

    def set_texel(self, texel: float, texture_size: float | int):
        """Warning: Need calc uv and 3d area"""
        assert self.area_3d != -1.0 and self.area_uv != -1.0, "Need calculate uv and 3d area"
        area_3d = math.sqrt(self.area_3d)
        area_uv = math.sqrt(self.area_uv) * texture_size
        if math.isclose(area_3d, 0.0, abs_tol=1e-6) or math.isclose(area_uv, 0.0, abs_tol=1e-6):
            return None  # TODO: Highlight islands with zero area
        scale = texel / (area_uv / area_3d)
        return self.scale(Vector((scale, scale)), self.bbox.center)

    # TODO: Implement Rotate 90 degrees and aspect ratio for bbox
    def rotate(self, angle: float, pivot: Vector, aspect: float = 1.0) -> bool:
        """Rotate a list of faces by angle (in radians) around a pivot
        :param angle: Angle in radians
        :param pivot: Pivot
        :param aspect: Aspect Ratio = Width / Height
        """
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            c_pivot = btypes.vec2f()
            c_pivot.x = pivot.x
            c_pivot.y = pivot.y
            return fastapi.FastAPI.lib.PyAdvIsland_rotate(
                self.faces, byref(self.umesh.c_umesh), angle, c_pivot, aspect)

        if math.isclose(angle, 0, abs_tol=0.0001):
            return False
        uv = self.umesh.uv

        if aspect != 1.0:
            rot_matrix = Matrix.Rotation(angle, 2)
            rot_matrix[0][1] = aspect * rot_matrix[0][1]
            rot_matrix[1][0] = rot_matrix[1][0] / aspect

            diff = pivot - (pivot @ rot_matrix)
            for face in self.faces:
                for crn in face.loops:
                    crn_uv = crn[uv]
                    crn_uv.uv = crn_uv.uv @ rot_matrix + diff
        else:
            rot_matrix = Matrix.Rotation(-angle, 2)
            diff = pivot - (rot_matrix @ pivot)
            vec_rotate = Vector.rotate
            for face in self.faces:
                for crn in face.loops:
                    crn_co = crn[uv].uv
                    vec_rotate(crn_co, rot_matrix)
                    crn_co += diff
        return True

    def rotate_simple(self, angle: float, aspect: float = 1.0) -> bool:
        """Rotate a list of faces by angle (in radians) around a world center"""
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_rotate_simple(self.faces, byref(self.umesh.c_umesh), angle, aspect)

        if math.isclose(angle, 0, abs_tol=0.0001):
            return False

        uv = self.umesh.uv
        if aspect != 1.0:
            rot_matrix = Matrix.Rotation(-angle, 2)
            rot_matrix[0][1] = aspect * rot_matrix[0][1]
            rot_matrix[1][0] = rot_matrix[1][0] / aspect

            for face in self.faces:
                for crn in face.loops:
                    crn_uv = crn[uv]
                    crn_uv.uv = crn_uv.uv @ rot_matrix
        else:
            vec_rotate = Vector.rotate
            rot_matrix = Matrix.Rotation(angle, 2)
            for face in self.faces:
                for crn in face.loops:
                    vec_rotate(crn[uv].uv, rot_matrix)
        return True

    def apply_aspect_ratio(self):
        scale = Vector((self.umesh.aspect, 1))
        return self.scale_simple(scale)

    def reset_aspect_ratio(self):
        scale = Vector((1 / self.umesh.aspect, 1))
        return self.scale_simple(scale)

    @contextlib.contextmanager
    def temp_aspect(self):
        self.apply_aspect_ratio()
        prev_aspect = self.umesh.aspect
        self.umesh.aspect = 1.0
        yield
        self.umesh.aspect = prev_aspect
        self.reset_aspect_ratio()

    def save_transform(self, flip_if_needed=False):
        return SaveTransform(self, flip_if_needed)

    def flat_3d_coords_to_numpy(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.flat_3d_coords, list)
            if self.flat_3d_coords:
                assert isinstance(self.flat_3d_coords[0], tuple)
                assert isinstance(self.flat_3d_coords[0][0], Vector)
                assert len(self.flat_3d_coords[0]) == 3

                tris_coords_3d = np.empty((len(self.flat_3d_coords), 3, 3), np.float32)

                fastapi.FastAPI.lib.PyAdvIsland_flat_3d_coords_to_numpy(
                    self.flat_3d_coords,
                    tris_coords_3d.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                )
                return tris_coords_3d

        return np.array([(pt_a.to_tuple(), pt_b.to_tuple(), pt_c.to_tuple())
                         for pt_a, pt_b, pt_c in self.flat_3d_coords], dtype=np.float32)

    def uv_coord_triplet_from_tris_to_numpy(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.uv_coord_triplet_from_tris, list)
            if self.uv_coord_triplet_from_tris:
                assert isinstance(self.uv_coord_triplet_from_tris[0], tuple)
                assert isinstance(self.uv_coord_triplet_from_tris[0][0], Vector)
                assert len(self.uv_coord_triplet_from_tris[0]) == 3
                assert len(self.uv_coord_triplet_from_tris[0][0]) == 2

                tris_coords_uv = np.empty((len(self.uv_coord_triplet_from_tris), 3, 2), np.float32)

                fastapi.FastAPI.lib.PyAdvIsland_uv_coord_triplet_from_tris_to_numpy(
                    self.uv_coord_triplet_from_tris,
                    tris_coords_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                )
                return tris_coords_uv

        return np.array(
            [(pt_a.to_tuple(), pt_b.to_tuple(), pt_c.to_tuple()) for pt_a, pt_b, pt_c in
             self.uv_coord_triplet_from_tris],
            dtype=np.float32,
        )

    def calc_uv_coord_triplet_from_tris(self):
        assert self.tris, "Calculate tris"

        uv = self.umesh.uv
        self.uv_coord_triplet_from_tris = [(t[0][uv].uv, t[1][uv].uv, t[2][uv].uv) for t in self.tris]

    def calc_tris_simple(self):
        tris_isl: list[tuple[BMLoop, BMLoop, BMLoop]] = []
        tris_isl_append = tris_isl.append
        for f in self:
            corners = f.loops
            n = len(corners)
            if n == 4:
                l1, l2, l3, l4 = corners
                tris_isl_append((l1, l2, l3))
                tris_isl_append((l3, l4, l1))
            elif n == 3:
                tris_isl_append(tuple(corners))
            else:
                first_crn = corners[0]
                for i in range(1, n - 1):
                    tris_isl_append((first_crn, corners[i], corners[i + 1]))

        self.tris = tris_isl
        return bool(tris_isl)

    def calc_flat_unique_uv_coords(self):
        uv = self.umesh.uv
        self.flat_unique_uv_coords = [crn[uv].uv for f in self for crn in f.loops]

    def calc_flat_3d_coords(self, scale_=None):
        assert self.tris, "Calculate tris"
        self.is_flat_3d_coords_scaled = bool(scale_)
        if scale_:
            self.flat_3d_coords = [
                (t[0].vert.co * scale_, t[1].vert.co * scale_, t[2].vert.co * scale_)
                for t in self.tris
            ]
        else:
            self.flat_3d_coords = [
                (t[0].vert.co, t[1].vert.co, t[2].vert.co) for t in self.tris
            ]

    def is_overlap(self, other: "AdvIsland"):
        tris_a = self.uv_coord_triplet_from_tris
        tris_b = other.uv_coord_triplet_from_tris
        assert tris_a and tris_b, "Calculate flat coordinates"
        if not self.bbox.is_isect(other.bbox):  # TODO: Add across isect, for improve performance.
            return False

        if self.bbox.is_isect_across(other.bbox):
            return True

        # Even the smallest island that doesn't intersect with any triangles
        # based on its bounding box can cause significant performance issues, so cut that case off.
        if self.bbox.area < other.bbox.area:
            if not self.bbox.isect_triangles(tris_b):
                return False
        else:
            if not other.bbox.isect_triangles(tris_a):
                return False

        # OverlapProcessing sorts by count, but there may be other use cases
        #  where an unsorted array of islands might be encountered.
        if len(tris_b) < len(tris_a):
            tris_a, tris_b = tris_b, tris_a

        # TODO: Use BVH (custom) instead.
        assert isinstance(tris_a[0], tuple)
        step_a = len(tris_a) // 10
        step_b = len(tris_b) // 10

        # Access by step.
        if min(step_a, step_b) != 0:
            for i in range(0, len(tris_a), step_a):
                a0, a1, a2 = tris_a[i]
                for b0, b1, b2 in tris_b:
                    if isect_tris_2d(a0, a1, a2, b0, b1, b2):
                        return True

            for i in range(0, len(tris_b), step_b):
                a0, a1, a2 = tris_b[i]
                for b0, b1, b2 in tris_a:
                    if isect_tris_2d(a0, a1, a2, b0, b1, b2):
                        return True

        for a0, a1, a2 in tris_a:
            for b0, b1, b2 in tris_b:
                if isect_tris_2d(a0, a1, a2, b0, b1, b2):
                    return True
        return False

    def calc_bbox(self) -> BBox:
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            c_bb = fastapi.FastAPI.lib.PyAdvIsland_calc_bbox(self.faces, byref(self.umesh.c_umesh))
            xmin = c_bb.xmin
            ymin = c_bb.xmax  # TODO: Implement c_BBox instead rctf
            xmax = c_bb.ymin
            ymax = c_bb.ymax
            self._bbox = BBox(xmin, xmax, ymin, ymax)
            return self._bbox


        if self.convex_coords:
            self._bbox = BBox.calc_bbox(self.convex_coords)
        elif self.uv_coord_triplet_from_tris:
            assert isinstance(self.uv_coord_triplet_from_tris[0], tuple)
            self._bbox = BBox.calc_bbox(itertools.chain.from_iterable(self.uv_coord_triplet_from_tris))
        else:
            self._bbox = BBox.calc_bbox_uv(self.faces, self.umesh.uv)
        return self._bbox

    @property
    def bbox(self) -> BBox:
        if self._bbox is None:
            self.calc_bbox()
        return self._bbox

    def calc_convex_points(self):
        if self.uv_coord_triplet_from_tris:
            true_flat_coords = []
            for tri in self.uv_coord_triplet_from_tris:
                true_flat_coords.extend(tri)

            convex_ids = mathutils.geometry.convex_hull_2d(true_flat_coords)
            self.convex_coords = [true_flat_coords[i] for i in convex_ids]
        else:
            uv = self.umesh.uv
            points = [crn[uv].uv for f in self.faces for crn in f.loops]  # NOTE: Points referenced to uv.
            self.convex_coords = [points[i] for i in mathutils.geometry.convex_hull_2d(points)]
        return self.convex_coords

    def calc_area_3d(self, scale=None, areas_to_weight=False):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            assert isinstance(self.tris, list)

            if scale:
                c_scale = btypes.vec3f()
                c_scale.x = scale.x
                c_scale.y = scale.y
                c_scale.z = scale.z
            else:
                c_scale = btypes.vec3f()
                c_scale.x = 1.0  # noqa
                c_scale.y = 1.0  # noqa
                c_scale.z = 1.0  # noqa

            if areas_to_weight:
                assert len(self.tris) > 0

            np_weight = np.empty(len(self.tris), np.float32)
            r_weight_size = ctypes.c_int()

            area = fastapi.FastAPI.lib.PyAdvIsland_calc_area_3d(
                self.faces,
                self.tris,
                byref(self.umesh.c_umesh),
                c_scale,
                areas_to_weight,
                np_weight.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                byref(r_weight_size)
            )
            assert isinstance(area, float)
            if areas_to_weight:
                assert r_weight_size.value > 0
                # self.weights = np_weight[:r_weight_size.value].copy()
                self.weights = np_weight[:r_weight_size.value]

            self.area_3d = area
            return area

        area = 0.0
        if self.flat_3d_coords and scale:
            if self.is_flat_3d_coords_scaled:
                scale = None

        it = self.flat_3d_coords
        if not it:
            it = ((a.vert.co, b.vert.co, c.vert.co) for a, b, c in self.tris)

        if areas_to_weight:
            assert self.tris, "AdvIsland.calc_area_3d. Calculate Tris."
            weight_append = self.weights.append
            if scale:
                if utils.vec_isclose(scale, scale.xxx):
                    x_component = abs(scale.x)
                    for va, vb, vc in it:
                        w = area_tri(va, vb, vc) * x_component
                        weight_append(w)
                        area += w
                else:
                    for va, vb, vc in it:
                        w = area_tri(va * scale, vb * scale, vc * scale)
                        weight_append(w)
                        area += w
            else:
                for va, vb, vc in it:
                    w = area_tri(va, vb, vc)
                    weight_append(w)
                    area += w
        elif scale:
            if self.tris:
                if utils.vec_isclose(scale, scale.xxx):  # Uniform Scale
                    for va, vb, vc in it:
                        area += area_tri(va, vb, vc)
                    area *= abs(scale.x) ** 2
                else:
                    for va, vb, vc in it:
                        area += area_tri(va * scale, vb * scale, vc * scale)
            else:
                if utils.vec_isclose(scale, scale.xxx):  # Uniform Scale
                    for f in self:
                        area += f.calc_area()
                    area *= abs(scale.z) ** 2
                else:
                    from ..utils import calc_face_area_3d

                    for f in self:
                        area += calc_face_area_3d(f, scale)
                    area *= 0.5
        else:
            for f in self:
                area += f.calc_area()

        self.area_3d = area
        return area

    def calc_area_uv(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            area = fastapi.FastAPI.lib.PyAdvIsland_calc_area_uv(self.faces, byref(self.umesh.c_umesh))
            assert isinstance(area, float)
            self.area_uv = area
            return area

        area = 0.0
        uv = self.umesh.uv
        if self.uv_coord_triplet_from_tris:
            flat_coords = self.uv_coord_triplet_from_tris
            assert isinstance(flat_coords[0], tuple)
            for triplet in flat_coords:
                area += area_tri(*triplet)
        elif self.tris:
            for crn_a, crn_b, crn_c in self.tris:
                area += area_tri(crn_a[uv].uv, crn_b[uv].uv, crn_c[uv].uv)
        else:
            from ..utils import calc_face_area_uv

            for f in self:
                area += calc_face_area_uv(f, uv)

        self.area_uv = area
        return area

    def calc_sub_islands_all(self) -> "Islands":
        self.set_tag()
        islands = [AdvIsland(i, self.umesh) for i in IslandsBase.calc_all_ex(self.umesh)]
        return Islands(islands, self.umesh)

    def should_flip_after_unwrap(self) -> bool:
        # TODO: It is necessary to determine the need for flipping based on how the parametrizer decides it
        #  (using pinned triangles and their weighted area), and use that to control flipping.
        return self.calc_signed_area() < 0.0


    def set_tag(self, tag=True):
        if tag:
            for f in self:
                f.tag = True
        else:
            for f in self:
                f.tag = False

    def set_corners_tag(self, tag=True):
        if tag:
            for f in self:
                for crn in f.loops:
                    crn.tag = True
        else:
            for f in self:
                for crn in f.loops:
                    crn.tag = False

    def set_boundary_tag(self, match_idx=False):
        is_boundary = utils.is_boundary_func(self.umesh)
        if match_idx:
            for f in self:
                idx = f.index
                for crn in f.loops:
                    crn.tag = is_boundary(crn) or crn.link_loop_radial_prev.face.index != idx
        else:
            for f in self:
                for crn in f.loops:
                    crn.tag = is_boundary(crn)


    def set_selected_crn_edge_tag(self):
        if self.umesh.sync and not self.umesh.sync_valid:
            for f in self:
                for crn in f.loops:
                    crn.tag = crn.edge.select
        else:
            if USE_GENERIC_UV_SYNC:
                for f in self:
                    for crn in f.loops:
                        crn.tag = crn.uv_select_edge
            else:
                uv = self.umesh.uv
                for f in self:
                    for crn in f.loops:
                        crn.tag = crn[uv].select_edge

    def iter_corners_by_tag(self):
        return (crn for f in self for crn in f.loops if crn.tag)

    def corners_iter(self):
        return (crn for f in self for crn in f.loops)

    def set_pins(self, state=True, ret_initially_unpinned=False) -> list[bmesh.types.BMLoopUV] | None:
        if ret_initially_unpinned:
            assert state
        uv = self.umesh.uv
        if ret_initially_unpinned:
            pinned_crn: list[bmesh.types.BMLoopUV] = []
            for f in self:
                for crn in f.loops:
                    crn_uv = crn[uv]
                    if not crn_uv.pin_uv:
                        crn_uv.pin_uv = True
                        pinned_crn.append(crn_uv)
            return pinned_crn
        else:
            for f in self:
                for crn in f.loops:
                    crn[uv].pin_uv = state
            return None


    def calc_selected_edge_corners_iter(self):
        if self.umesh.sync and not self.umesh.sync_valid:
            return (crn for f in self for crn in f.loops if crn.edge.select)
        if USE_GENERIC_UV_SYNC:
            return (crn for f in self for crn in f.loops if crn.uv_select_edge)
        else:
            uv = self.umesh.uv
            return (crn for f in self for crn in f.loops if crn[uv].select_edge)

    def calc_signed_area(self) -> float:
        uv = self.umesh.uv
        signed_area = 0.0
        for f in self.faces:
            uvs: list[Vector] = [crn[uv].uv for crn in f.loops]
            for i in range(len(uvs)):
                signed_area += uvs[i - 1].cross(uvs[i])
        return signed_area

    @property
    def select(self):
        raise NotImplementedError()

    if USE_GENERIC_UV_SYNC:

        @select.setter
        def select(self, state: bool):
            # TODO: Use bm.foreach
            if self.umesh.sync:
                if self.umesh.sync_valid:
                    self.umesh.bm.uv_select_foreach_set_from_mesh(
                        state, faces=self.faces, sticky_select_mode="DISABLED"
                    )

                # Additional select in 3D.
                if state:
                    for face in self.faces:
                        face.select = True  # FAST_LOAD
                else:
                    for face in self.faces:
                        face.select = False
            else:
                for face in self.faces:
                    face.uv_select = state
                    for crn in face.loops:
                        crn.uv_select_vert = state
                        crn.uv_select_edge = state

    else:

        @select.setter
        def select(self, state: bool):
            if self.umesh.sync:
                for face in self.faces:
                    face.select = state
            else:
                uv = self.umesh.uv
                for face in self.faces:
                    for crn in face.loops:
                        luv = crn[uv]
                        luv.select = state
                        luv.select_edge = state

    def hide_first(self):
        if self.umesh.sync:
            for face in self.faces:
                face.hide_set(True)
        else:
            for face in self.faces:
                face.select = False

    def hide_for_unwrap(self):
        if self.umesh.sync:
            for face in self.faces:
                face.hide_set(True)
        else:
            for face in self.faces:
                face.select = False

    def unhide_for_unwrap(self):
        if self.umesh.sync:
            for face in self.faces:
                face.hide_set(False)
        else:
            for face in self.faces:
                face.select = True

    ##################################################
    # Selection Check Start.
    ##################################################
    def is_full_face_selected(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_is_full_face_selected(self.faces, byref(self.umesh.c_umesh))

        if self.umesh.sync and not self.umesh.sync_valid:
            return all(f.select for f in self)

        if USE_GENERIC_UV_SYNC:
            return all(f.uv_select for f in self)
        else:
            uv = self.umesh.uv
            return all(crn[uv].select for f in self for crn in f.loops)

    def is_full_face_deselected(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            # print(f"ob_item address: {ctypes.addressof(c_list.ob_item.contents):#x}")
            return fastapi.FastAPI.lib.PyAdvIsland_is_full_face_deselected(self.faces, byref(self.umesh.c_umesh))

        if self.umesh.sync and not self.umesh.sync_valid:
            return not any(f.select for f in self)

        if USE_GENERIC_UV_SYNC:
            return not any(f.uv_select for f in self)
        else:
            uv = self.umesh.uv
            return not any(crn[uv].select for f in self for crn in f.loops)

    def is_full_edge_deselected(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_is_full_edge_deselected(self.faces, byref(self.umesh.c_umesh))

        if self.umesh.sync and not self.umesh.sync_valid:
            return not any(e.select for f in self for e in f.edges)

        if USE_GENERIC_UV_SYNC:
            return not any(crn.uv_select_edge for f in self for crn in f.loops)
        else:
            uv = self.umesh.uv
            return not any(crn[uv].select_edge for f in self for crn in f.loops)

    def is_full_vert_deselected(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_is_full_vert_deselected(self.faces, byref(self.umesh.c_umesh))

        if self.umesh.sync and not self.umesh.sync_valid:
            return not any(v.select for f in self for v in f.verts)

        if USE_GENERIC_UV_SYNC:
            return not any(crn.uv_select_vert for f in self for crn in f.loops)
        else:
            uv = self.umesh.uv
            return not any(crn[uv].select for f in self for crn in f.loops)

    def is_full_deselected_by_context(self):
        match self.umesh.elem_mode:
            case "VERT":
                return self.is_full_vert_deselected()
            case "EDGE":
                return self.is_full_edge_deselected()
            case _:
                return self.is_full_face_deselected()

    def is_partial_vert_selected(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_is_partial_vert_selected(self.faces, byref(self.umesh.c_umesh))

        if self.umesh.sync and not self.umesh.sync_valid:
            return not utils.all_equal(v.select for face in self for v in face.verts)

        if USE_GENERIC_UV_SYNC:
            return not utils.all_equal(crn.uv_select_vert for face in self for crn in face.loops)
        else:
            uv = self.umesh.uv
            return not utils.all_equal(crn[uv].select for face in self for crn in face.loops)

    def is_partial_edge_selected(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_is_partial_edge_selected(self.faces, byref(self.umesh.c_umesh))

        if self.umesh.sync and not self.umesh.sync_valid:
            return not utils.all_equal(e.select for face in self for e in face.edges)

        if USE_GENERIC_UV_SYNC:
            return not utils.all_equal(
                crn.uv_select_edge for face in self for crn in face.loops
            )
        else:
            uv = self.umesh.uv
            return not utils.all_equal(crn[uv].select_edge for face in self for crn in face.loops)

    def is_partial_face_selected(self) -> bool:
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_is_partial_face_selected(self.faces, byref(self.umesh.c_umesh))

        if self.umesh.sync and not self.umesh.sync_valid:
            return not utils.all_equal(f.select for f in self)

        if USE_GENERIC_UV_SYNC:
            return not utils.all_equal(f.uv_select for f in self)
        else:
            uv = self.umesh.uv
            return not utils.all_equal(all(crn[uv].select_edge for crn in face.loops) for face in self)

    def is_partial_selected_by_contex(self):
        umesh = self.umesh
        if umesh.elem_mode == "VERT":
            return self.is_partial_vert_selected()
        elif self.umesh.elem_mode == "EDGE":
            return self.is_partial_edge_selected()
        else:
            return self.is_partial_face_selected()

    ##################################################
    # Selection Check End.
    ##################################################
    def get_materials(self) -> tuple[str, ...]:
        indexes = list({f.material_index for f in self.faces})
        indexes.sort()

        material_slots = self.umesh.obj.material_slots
        return tuple(
            material_slots[idx].name if idx < len(material_slots) else "" for idx in indexes
        )

    def mark_seam(self, additional=False):
        uv = self.umesh.uv
        if self.umesh.sync:
            for f in self.faces:
                for crn in f.loops:
                    pair = crn.link_loop_radial_prev
                    if crn == pair or pair.face.hide:
                        crn.edge.seam = True
                        continue
                    seam = not (
                        crn[uv].uv == pair.link_loop_next[uv].uv
                        and crn.link_loop_next[uv].uv == pair[uv].uv
                    )
                    if additional:
                        crn.edge.seam |= seam
                    else:
                        crn.edge.seam = seam
        else:
            for f in self.faces:
                for crn in f.loops:
                    pair = crn.link_loop_radial_prev
                    if crn == pair or not pair.face.select:
                        crn.edge.seam = True
                        continue
                    seam = not (
                        crn[uv].uv == pair.link_loop_next[uv].uv
                        and crn.link_loop_next[uv].uv == pair[uv].uv
                    )
                    if additional:
                        crn.edge.seam |= seam
                    else:
                        crn.edge.seam = seam

    def mark_seams_only_with_other_islands(self):
        """Adds additional seams on top of existing ones, on edges shared with other islands."""
        self_faces = set(self.faces)
        for f in self.faces:
            for crn in f.loops:
                shared_crn = crn.link_loop_radial_prev
                if crn == shared_crn:
                    crn.edge.seam = True
                    continue

                crn.edge.seam |= shared_crn.face not in self_faces

    def calc_max_uv_area_face(self):
        uv = self.umesh.uv
        return max(self, key=lambda f: utils.calc_face_area_uv(f, uv))

    def has_flip_with_noflip(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            from .. import btypes
            assert isinstance(self.faces, list)
            return fastapi.FastAPI.lib.PyAdvIsland_has_flip_with_noflip(self.faces, byref(self.umesh.c_umesh))

        from ..utils import is_flipped_uv

        uv = self.umesh.uv
        flip_state = is_flipped_uv(self[-1], uv)
        for f in self:
            if flip_state != is_flipped_uv(f, uv):
                return True
        return False

    def has_constraints_edge(self, selected=False):
        constr_attr = self.umesh.bm.edges.layers.int.get("univ_constraints")
        if constr_attr:
            if selected:
                get_edge_select = utils.get_edge_select_simple_func(self.umesh)
                # TODO: Check accidentally selected verts and edges (by mode)
                # TODO: Check with linked edge
                edges = (crn for f in self.faces for crn in f.loops if get_edge_select(crn))
            else:
                edges = (crn for f in self.faces for crn in f.loops)

            for crn in edges:
                edge_bits = crn.edge[constr_attr]
                if edge_bits:
                    for i, crn_l in enumerate(crn.edge.link_loops):
                        if crn == crn_l:
                            if i == 16:
                                break

                            shift = i * 2
                            bits = (edge_bits >> shift) & 3
                            if bits in (2, 3, 1):  # Diagonal/Vertical/Horizontal.
                                return True
                            break
        return False

    def calc_islands_by_flip_with_mark_seam(self) -> "tuple[Islands, Islands]":
        """Warning: All 'bm.faces' must be untagged"""
        from ..utils import is_flipped_uv
        from itertools import chain
        u = self.umesh
        uv = u.uv
        no_flipped_faces = set()
        flipped_faces = set()
        for f in self:
            if is_flipped_uv(f, uv):
                flipped_faces.add(f)
            else:
                no_flipped_faces.add(f)
        # assert no_flipped_faces and flipped_faces

        # NOTE: The is_flipped check may be inconsistent and return an empty array,
        #  which can trigger various checks, so we return an empty list.
        noflip = []
        flipped = []
        if no_flipped_faces:
            noflip = Islands([AdvIsland(i, u) for i in Islands.calc_from_faces_iter_ex(u, no_flipped_faces)], u)

        if flipped_faces:
            flipped = Islands([AdvIsland(i, u) for i in Islands.calc_from_faces_iter_ex(u, flipped_faces)], u)

        assert sum(len(i) for i in chain(noflip, flipped)) == len(self), "Invisible faces affected"

        return noflip, flipped


    def __str__(self):
        return f"Advanced Island. Faces count = {len(self.faces)}, Tris Count = {len(self.tris)}"

    def __iter__(self):
        return iter(self.faces)

    def __getitem__(self, idx) -> BMFace:
        return self.faces[idx]

    def __len__(self):
        return len(self.faces)

    def __bool__(self):
        return bool(self.faces)

    def __hash__(self):
        return hash(self[0])

class IslandsBase:
    def __init__(self, islands=(), umesh: _umesh.UMesh | utils.NoInit = utils.NoInit()):
        self.islands: list[AdvIsland] | tuple = islands
        self.umesh: _umesh.UMesh | utils.NoInit = umesh
        self.value: float | int | Vector = -1  # value for different purposes

    @staticmethod
    def calc_iter_without_ms_ex(umesh: _umesh.UMesh):
        uv = umesh.uv
        island: list[BMFace] = []

        for face in umesh.bm.faces:
            if not face.tag:  # Skip unselected and appended faces
                continue
            face.tag = False  # Tag first element in island (don't add again)

            parts_of_island = [face]  # Container collector of island elements
            temp = []  # Container for get elements from loop from parts_of_island

            while parts_of_island:  # Blank list == all faces of the island taken
                for f in parts_of_island:
                    for l in f.loops:  # Running through all the neighboring faces
                        shared_crn = l.link_loop_radial_prev
                        ff = shared_crn.face
                        if not ff.tag:
                            continue
                        if (
                            l[uv].uv == shared_crn.link_loop_next[uv].uv
                            and l.link_loop_next[uv].uv == shared_crn[uv].uv
                        ):
                            temp.append(ff)
                            ff.tag = False

                island.extend(parts_of_island)
                parts_of_island = temp
                temp = []

            yield island
            island = []

    @staticmethod
    def calc_iter_non_manifold_ex(umesh: _umesh.UMesh):
        uv = umesh.uv
        island: list[BMFace] = []

        for face in umesh.bm.faces:
            if not face.tag:  # Skip unselected and appended faces
                continue
            face.tag = False  # Tag first element in island (don't add again)

            parts_of_island = [face]  # Container collector of island elements
            temp = []  # Container for get elements from loop from parts_of_island

            while parts_of_island:  # Blank list == all faces of the island taken
                for f in parts_of_island:
                    for l in f.loops:  # Running through all the neighboring faces
                        shared_crn = l.link_loop_radial_prev
                        ff = shared_crn.face
                        if not ff.tag:
                            continue
                        if l.edge.seam:  # Skip if seam
                            continue
                        if (
                            l[uv].uv == shared_crn.link_loop_next[uv].uv
                            or l.link_loop_next[uv].uv == shared_crn[uv].uv
                        ):
                            temp.append(ff)
                            ff.tag = False

                island.extend(parts_of_island)
                parts_of_island = temp
                temp = []

            yield island
            island = []

    @staticmethod
    def calc_iter_non_manifold_without_ms_ex(umesh: _umesh.UMesh):
        uv = umesh.uv
        island: list[BMFace] = []

        for face in umesh.bm.faces:
            if not face.tag:  # Skip unselected and appended faces
                continue
            face.tag = False  # Tag first element in island (don't add again)

            parts_of_island = [face]  # Container collector of island elements
            temp = []  # Container for get elements from loop from parts_of_island

            while parts_of_island:  # Blank list == all faces of the island taken
                for f in parts_of_island:
                    for l in f.loops:  # Running through all the neighboring faces
                        shared_crn = l.link_loop_radial_prev
                        ff = shared_crn.face
                        if not ff.tag:
                            continue
                        if (
                            l[uv].uv == shared_crn.link_loop_next[uv].uv
                            or l.link_loop_next[uv].uv == shared_crn[uv].uv
                        ):
                            temp.append(ff)
                            ff.tag = False

                island.extend(parts_of_island)
                parts_of_island = temp
                temp = []

            yield island
            island = []

    @staticmethod
    def calc_iter_ex(umesh: _umesh.UMesh):
        uv = umesh.uv
        island: list[BMFace] = []

        for face in umesh.bm.faces:
            if not face.tag:
                continue
            face.tag = False

            parts_of_island = [face]
            temp = []

            while parts_of_island:
                for f in parts_of_island:
                    for l in f.loops:
                        shared_crn = l.link_loop_radial_prev
                        ff = shared_crn.face
                        if not ff.tag:
                            continue
                        if l.edge.seam:  # Skip if seam
                            continue
                        if (
                            l[uv].uv == shared_crn.link_loop_next[uv].uv
                            and l.link_loop_next[uv].uv == shared_crn[uv].uv
                        ):
                            temp.append(ff)
                            ff.tag = False

                island.extend(parts_of_island)
                parts_of_island = temp
                temp = []

            yield island
            island = []

    @staticmethod
    def calc_from_faces_iter_ex(umesh: _umesh.UMesh, faces: set[BMFace] | list[BMFace], *, with_seams=True):
        island: list[BMFace] = []
        if not isinstance(faces, set):
            faces = set(faces)

        is_boundary = utils.is_boundary_func(umesh, with_seam=with_seams)
        visited = set()
        for face in faces:
            if face in visited:
                continue
            visited.add(face)
            parts_of_island = [face]

            stack = []
            while parts_of_island:
                for f in parts_of_island:
                    for crn in f.loops:
                        shared_crn = crn.link_loop_radial_prev
                        ff = shared_crn.face
                        if (ff in visited) or (ff not in faces) or is_boundary(crn):
                            continue

                        stack.append(ff)
                        visited.add(ff)

                island.extend(parts_of_island)
                parts_of_island = stack
                stack = []

            yield island
            island = []

    @staticmethod
    def calc_material_iter_ex(umesh: _umesh.UMesh):
        uv = umesh.uv
        island: list[BMFace] = []

        for face in umesh.bm.faces:
            if not face.tag:
                continue
            face.tag = False

            parts_of_island = [face]
            temp = []

            while parts_of_island:
                for f in parts_of_island:
                    for l in f.loops:
                        shared_crn = l.link_loop_radial_prev
                        ff = shared_crn.face
                        if not ff.tag:
                            continue
                        if l.edge.seam:  # Skip if seam
                            continue
                        if ff.material_index != f.material_index:  # Skip if other material
                            continue
                        if (
                            l[uv].uv == shared_crn.link_loop_next[uv].uv
                            and l.link_loop_next[uv].uv == shared_crn[uv].uv
                        ):
                            temp.append(ff)
                            ff.tag = False

                island.extend(parts_of_island)
                parts_of_island = temp
                temp = []

            yield island
            island = []

    @staticmethod
    def calc_all_ex(umesh: _umesh.UMesh):
        uv = umesh.uv
        angle = umesh.value
        island: list[BMFace] = []

        for face in umesh.bm.faces:
            if not face.tag:
                continue
            face.tag = False

            parts_of_island = [face]
            temp = []

            while parts_of_island:
                for f in parts_of_island:
                    for l in f.loops:
                        shared_crn = l.link_loop_radial_prev
                        ff = shared_crn.face
                        if not ff.tag:
                            continue
                        if not l.edge.smooth:  # Skip by sharp
                            continue
                        if l.edge.calc_face_angle() >= angle:  # Skip by angle
                            continue
                        if l.edge.seam:  # Skip if seam
                            continue
                        if ff.material_index != f.material_index:  # Skip if other material
                            continue
                        if (
                            l[uv].uv == shared_crn.link_loop_next[uv].uv
                            and l.link_loop_next[uv].uv == shared_crn[uv].uv
                        ):
                            temp.append(ff)
                            ff.tag = False

                island.extend(parts_of_island)
                parts_of_island = temp
                temp = []

            yield island
            island = []

    ########################################
    # Calc Islands Start
    ########################################

    @classmethod
    def calc_non_selected(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        """NOTE: Used in Stack"""
        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            return cls()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        umesh.tag_non_selected_faces()
        islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        return cls(islands, umesh)

    @classmethod
    def calc_visible(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        umesh.tag_by_visible_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        return cls(islands, umesh)

    @classmethod
    def calc_selected(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        if umesh.is_full_face_deselected:
            return cls()
        umesh.tag_by_selected_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        return cls(islands, umesh)

    @classmethod
    def calc_partial_selected(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        if umesh.is_full_face_deselected:
            return cls()

        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            return cls()

        umesh.tag_by_visible_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        islands = []
        for faces in calc_iter_ex(umesh):
            isl = AdvIsland(faces, umesh)
            if isl.is_partial_face_selected():
                islands.append(isl)
        return cls(islands, umesh)

    @classmethod
    def calc_partial_selected_by_context(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        if not umesh.sync:
            if umesh.is_full_face_deselected:
                return cls()

        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            return cls()

        if umesh.elem_mode == "VERT":
            if umesh.is_full_vert_deselected:
                return cls()
        elif umesh.elem_mode == "EDGE":
            if umesh.is_full_edge_deselected:
                return cls()
        else:
            if umesh.is_full_face_deselected:
                return cls()

        umesh.tag_by_visible_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        islands = []
        for faces in calc_iter_ex(umesh):
            isl = AdvIsland(faces, umesh)
            if isl.is_partial_selected_by_contex():
                islands.append(isl)

        return cls(islands, umesh)

    @classmethod
    def calc_extended(cls, umesh: _umesh.UMesh, *, with_seams: bool = True) -> "IslandsBase | Islands":
        if umesh.is_full_face_deselected:
            return cls()
        umesh.tag_by_visible_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        if umesh.sync and umesh.is_full_face_deselected:
            islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        else:
            islands = []
            for faces in calc_iter_ex(umesh):
                isl = AdvIsland(faces, umesh)
                if not isl.is_full_face_deselected():
                    islands.append(isl)

        return cls(islands, umesh)

    @classmethod
    def calc_extended_by_context(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        """Get islands with vertex select."""
        if umesh.sync:
            if umesh.elem_mode == "FACE":
                if umesh.is_full_face_deselected:
                    return cls()
            elif umesh.elem_mode == "VERT":
                if umesh.is_full_vert_deselected:
                    return cls()
            else:
                if umesh.is_full_edge_deselected:
                    return cls()
        else:
            if umesh.is_full_face_deselected:
                return cls()

        umesh.tag_by_visible_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        else:
            islands = []
            for faces in calc_iter_ex(umesh):
                isl = AdvIsland(faces, umesh)
                if not isl.is_full_deselected_by_context():
                    islands.append(isl)
        return cls(islands, umesh)

    @classmethod
    def calc_extended_any_vert_non_manifold(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        """Calc any verts selected islands"""
        if umesh.sync:
            if umesh.elem_mode == "FACE":
                if umesh.is_full_face_deselected:
                    return cls()
            elif umesh.elem_mode == "VERT":
                if umesh.is_full_vert_deselected:
                    return cls()
            else:
                if umesh.is_full_edge_deselected:
                    return cls()
        else:
            if umesh.is_full_face_deselected:
                return cls()

        umesh.tag_by_visible_faces()

        calc_iter_ex = (
            cls.calc_iter_non_manifold_ex
            if with_seams
            else cls.calc_iter_non_manifold_without_ms_ex
        )
        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        else:
            islands = []
            for faces in calc_iter_ex(umesh):
                isl = AdvIsland(faces, umesh)
                if not isl.is_full_vert_deselected():
                    islands.append(isl)
        return cls(islands, umesh)

    @classmethod
    def calc_extended_any_edge_non_manifold(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        """Calc any edges selected islands"""
        if umesh.sync:
            if umesh.elem_mode == "FACE":
                if umesh.is_full_face_deselected:
                    return cls()
            elif umesh.elem_mode == "VERT":
                if umesh.is_full_vert_deselected:
                    return cls()
            else:
                if umesh.is_full_edge_deselected:
                    return cls()
        else:
            if umesh.is_full_face_deselected:
                return cls()

        umesh.tag_by_visible_faces()
        calc_iter_ex = (
            cls.calc_iter_non_manifold_ex
            if with_seams
            else cls.calc_iter_non_manifold_without_ms_ex
        )
        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        else:
            islands = []
            for faces in calc_iter_ex(umesh):
                isl = AdvIsland(faces, umesh)
                if not isl.is_full_edge_deselected():
                    islands.append(isl)
        return cls(islands, umesh)

    @classmethod
    def calc_extended_any_edge(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        """Calc any edges selected islands, with markseam"""
        if umesh.sync:
            if umesh.elem_mode == "FACE":
                if umesh.is_full_face_deselected:
                    return cls()
            else:
                if umesh.is_full_edge_deselected:
                    return cls()
        else:
            if umesh.is_full_face_deselected:
                return cls()

        umesh.tag_by_visible_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_ex
        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        else:
            islands = []
            for faces in calc_iter_ex(umesh):
                isl = AdvIsland(faces, umesh)
                if not isl.is_full_edge_deselected():
                    islands.append(isl)
        return cls(islands, umesh)

    @classmethod
    def calc_visible_non_manifold(cls, umesh: _umesh.UMesh, with_seams: bool = True):
        umesh.tag_by_visible_faces()

        calc_iter_ex = (
            cls.calc_iter_non_manifold_ex
            if with_seams
            else cls.calc_iter_non_manifold_without_ms_ex
        )
        islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        return cls(islands, umesh)

    @classmethod
    def calc_non_full_selected(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        if umesh.sync:
            if umesh.is_full_face_selected_for_avoid_force_explicit_check:
                return cls()
        else:
            if umesh.is_full_face_deselected:
                return cls()

        umesh.tag_by_visible_faces()

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        islands = []
        for faces in calc_iter_ex(umesh):
            isl = AdvIsland(faces, umesh)
            if not isl.is_full_face_selected():
                islands.append(isl)

        return cls(islands, umesh)

    @classmethod
    def calc_non_selected_extended(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        umesh.tag_by_visible_faces()
        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        islands = []
        for faces in calc_iter_ex(umesh):
            isl = AdvIsland(faces, umesh)
            if isl.is_full_face_deselected():
                islands.append(isl)

        return cls(islands, umesh)

    @classmethod
    def calc_extended_or_visible(
        cls, umesh: _umesh.UMesh, *, extended, with_seams: bool = True
    ) -> "typing.Self":
        if extended:
            return cls.calc_extended(umesh, with_seams=with_seams)
        return cls.calc_visible(umesh, with_seams=with_seams)

    @classmethod
    def calc_with_hidden(cls, umesh: _umesh.UMesh, *, with_seams: bool = True):
        umesh.tag_all_faces(state=True)

        calc_iter_ex = cls.calc_iter_ex if with_seams else cls.calc_iter_without_ms_ex
        islands = [AdvIsland(i, umesh) for i in calc_iter_ex(umesh)]
        return cls(islands, umesh)


class Islands(IslandsBase):

    def move(self, delta: Vector) -> bool:
        return bool(sum(island.move(delta) for island in self.islands))

    def set_position(self, to, _from):
        return bool(sum(island.set_position(to, _from) for island in self.islands))

    def scale(self, scale: Vector, pivot: Vector) -> bool:
        return bool(sum(island.scale(scale, pivot) for island in self.islands))

    def scale_with_move(self, scale: Vector, delta: Vector, pivot: Vector) -> bool:
        return bool(sum(island.scale_with_move(scale, delta, pivot) for island in self.islands))

    def scale_simple(self, scale: Vector):
        return bool(sum(island.scale_simple(scale) for island in self.islands))

    def apply_aspect_ratio(self):
        scale = Vector((self.umesh.aspect, 1))
        return self.scale_simple(scale)

    def reset_aspect_ratio(self):
        scale = Vector((1 / self.umesh.aspect, 1))
        return self.scale_simple(scale)

    def rotate(self, angle: float, pivot: Vector, aspect: float = 1.0) -> bool:
        return bool(sum(island.rotate(angle, pivot, aspect) for island in self.islands))

    def rotate_simple(self, angle: float, aspect: float = 1.0):
        return bool(sum(island.rotate_simple(angle, aspect) for island in self.islands))

    def calc_bbox(self) -> BBox:
        general_bbox = BBox()
        for island in self.islands:
            general_bbox.union(island.calc_bbox())
        return general_bbox

    def indexing(self):
        if sum(len(isl) for isl in self.islands) != len(self.umesh.bm.faces):
            for f in self.umesh.bm.faces:
                f.index = -1
        for idx, island in enumerate(self.islands):
            for face in island:
                face.index = idx

    def should_flip_after_unwrap(self) -> bool:
        # TODO: It is necessary to determine the need for flipping based on how the parametrizer decides it
        #  (using pinned triangles and their weighted area), and use that to control flipping.
        assert type(self) == Islands

        uv = self.umesh.uv
        get_area = utils.calc_signed_face_area_uv
        signed_area = sum(get_area(f, uv) for isl in self for f in isl)
        return signed_area < 0.0

    def calc_tris(self):
        # TODO: if len(corners) == len(faces)*3: full triangulated
        triangulated_islands: list[list[tuple[BMLoop, BMLoop, BMLoop]]]
        triangulated_islands = [[] for _ in range(len(self.islands))]

        loop_triangles = self.umesh.bm.calc_loop_triangles()
        self.indexing()

        for tris in loop_triangles:
            idx = tris[0].face.index
            if idx != -1:
                triangulated_islands[idx].append(tris)

        for isl, tris_isl in zip(self.islands, triangulated_islands):
            isl.tris = tris_isl

    def calc_tris_simple(self):
        for isl in self.islands:
            isl.calc_tris_simple()

    def calc_uv_coord_triplet_from_tris(self):
        for island in self.islands:
            island.calc_uv_coord_triplet_from_tris()


    def calc_flat_unique_uv_coords(self):
        for island in self.islands:
            island.calc_flat_unique_uv_coords()

    def calc_flat_3d_coords(self, scale=None):
        for island in self.islands:
            island.calc_flat_3d_coords(scale)

    def calc_area_3d(self, scale=None, areas_to_weight=False):
        return sum(isl.calc_area_3d(scale, areas_to_weight) for isl in self)

    def calc_area_uv(self):
        return sum(isl.calc_area_uv() for isl in self)

    def __iter__(self) -> typing.Iterator[AdvIsland]:
        return iter(self.islands)

    def __getitem__(self, idx) -> AdvIsland:
        return self.islands[idx]

    def __bool__(self):
        return bool(self.islands)

    def __len__(self):
        return len(self.islands)

    def __str__(self):
        total_faces = sum(len(isl) for isl in self.islands)
        return f"Islands count = {len(self.islands)}, Total Faces ={total_faces}"


class UnionIslandsController:
    def __init__(self, islands):
        self._islands = islands

    @property
    def update_tag(self):
        return any(isl.umesh.update_tag for isl in self._islands)

    @update_tag.setter
    def update_tag(self, value):
        for isl in self._islands:
            isl.umesh.update_tag = value

    @property
    def aspect(self):
        return float(np.mean([isl.umesh.aspect for isl in self._islands]))

    @property
    def sync(self):
        return self._islands[0].umesh.sync


class UnionIslands(Islands):
    def __init__(self, islands: list[AdvIsland]):
        super().__init__([])
        self.islands: list[AdvIsland] = islands
        self.umesh: UnionIslandsController = UnionIslandsController(islands)
        # self.flat_coords = []
        self.convex_coords = []
        self._bbox = None

    def calc_bbox(self, force=True) -> BBox:
        self._bbox = BBox()
        if force:
            for island in self.islands:
                self._bbox.union(island.calc_bbox())
        else:
            for island in self.islands:
                self._bbox.union(island.bbox)
        return self._bbox

    @property
    def bbox(self) -> BBox:
        if self._bbox is None:
            self.calc_bbox()
        return self._bbox

    @property
    def area_3d(self) -> float:
        return sum(isl.area_3d for isl in self)

    @property
    def area_uv(self) -> float:
        return sum(isl.area_uv for isl in self)

    def set_texel(self, texel: float, texture_size: float | int):
        """Warning: Need calc uv and 3d area"""
        assert (
            self.islands[0].area_3d != -1.0 and self.islands[0].area_uv != -1.0
        ), "Need calculate uv and 3d area"
        area_3d = math.sqrt(self.area_3d)
        area_uv = math.sqrt(self.area_uv) * texture_size
        if math.isclose(area_3d, 0.0, abs_tol=1e-6) or math.isclose(area_uv, 0.0, abs_tol=1e-6):
            return None
        scale = texel / (area_uv / area_3d)
        return self.scale(Vector((scale, scale)), self.bbox.center)

    @property
    def flat_3d_coords(self):
        return itertools.chain.from_iterable(isl.flat_3d_coords for isl in self)

    def flat_3d_coords_to_numpy(self):
        return np.concatenate([isl.flat_3d_coords_to_numpy() for isl in self.islands])

    def uv_coord_triplet_from_tris_to_numpy(self):
        return np.concatenate([isl.uv_coord_triplet_from_tris_to_numpy() for isl in self.islands])

    @property
    def uv_coord_triplet_from_tris(self):
        return itertools.chain.from_iterable(isl.uv_coord_triplet_from_tris for isl in self)


    @property
    def weights(self):
        return itertools.chain.from_iterable(isl.weights for isl in self)

    @property
    def flat_unique_uv_coords(self):
        return itertools.chain.from_iterable(isl.flat_unique_uv_coords for isl in self)

    @property
    def select(self):
        raise

    @select.setter
    def select(self, value):
        # Used for inexact overlap (de)select.
        for isl in self:
            isl.select = value

    def calc_area_uv(self):
        return sum(isl.calc_area_uv() for isl in self)

    def calc_convex_points(self):
        points: list[Vector] = []
        if self[0].convex_coords:  # noqa
            for island in self:
                points.extend(island.convex_coords)  # noqa
            self.convex_coords = [points[i] for i in mathutils.geometry.convex_hull_2d(points)]
            return self.convex_coords
        elif self[0].uv_coord_triplet_from_tris:  # noqa
            for island in self:
                for tri in island.uv_coord_triplet_from_tris:
                    points.extend(tri)
            self.convex_coords = [points[i] for i in mathutils.geometry.convex_hull_2d(points)]
            return self.convex_coords
        else:
            for island in self:
                uv = island.umesh.uv
                points.extend(
                    [l[uv].uv for f in island for l in f.loops]
                )  # Warning: points referenced to uv
            self.convex_coords = [points[i] for i in mathutils.geometry.convex_hull_2d(points)]
            return self.convex_coords

    @staticmethod
    def calc_overlapped_island_groups(adv_islands: list[AdvIsland], threshold=None) -> list["UnionIslands | AdvIsland"]:
        """Warning: Tags should be the default. Optimal Threshold = 0.0005"""
        if not adv_islands:
            return []
        islands_group = []
        union_islands: "list[AdvIsland | ExactOverlap]" = []
        single_islands = []

        adv_islands.sort(key=lambda isl_: len(isl_.uv_coord_triplet_from_tris))

        # Overlap any parts.
        if threshold is None:
            for island_first in adv_islands:
                if not island_first.tag:
                    continue
                island_first.tag = False

                union_islands.append(island_first)
                compare_index = 0
                while True:
                    if compare_index > len(union_islands) - 1:
                        islands_group.append(UnionIslands(union_islands))
                        union_islands = []
                        break

                    for isl in adv_islands:
                        if not isl.tag:
                            continue
                        if union_islands[compare_index].is_overlap(isl):
                            isl.tag = False
                            union_islands.append(isl)
                    compare_index += 1

        # Exact overlap, by threshold.
        else:
            class ExactOverlap:
                def __init__(self, island):
                    from mathutils.kdtree import KDTree

                    self.island = island
                    self.coords: list | None = None
                    self.kdtree: KDTree | None = None

                def calc_data(self):
                    uv = self.island.umesh.uv
                    self.coords = [crn[uv].uv for f in self.island for crn in f.loops]
                    self.kdtree = utils.KDTree_from_coords(self.coords, dimensions=2)

                def compare(self, other, threshold_):
                    if self.coords is None:
                        self.calc_data()
                    if other.coords is None:
                        other.calc_data()

                    k = self.kdtree
                    for co in other.coords:
                        if k.find(co)[2] > threshold_:
                            return False

                    k = other.kdtree
                    for co in self.coords:
                        if k.find(co)[2] > threshold_:
                            return False

                    return True

            # Reduce islands by len.
            islands_by_len: defaultdict[int, list[AdvIsland]] = defaultdict(list)
            for isl in adv_islands:
                islands_by_len[len(isl)].append(isl)

            islands_by_len_ = islands_by_len.copy()
            for size, list_of_isl in islands_by_len.items():
                if len(list_of_isl) == 1:
                    single_island = islands_by_len_.pop(size)[0]
                    single_islands.append(single_island)

            # Reduce by KDTree.
            for finished_reduced_islands in islands_by_len_.values():
                exact_islands: list[ExactOverlap] = []
                for fin_isl in finished_reduced_islands:
                    exact_isl = ExactOverlap(fin_isl)
                    exact_islands.append(exact_isl)

                for island_first in exact_islands:
                    if not island_first.island.tag:
                        continue
                    island_first.island.tag = False

                    union_islands.append(island_first)
                    compare_index = 0
                    while True:
                        if compare_index > len(union_islands) - 1:
                            if len(union_islands) == 1:
                                single_islands.append(union_islands[0].island)
                            else:
                                islands_group.append(
                                    UnionIslands([exact_.island for exact_ in union_islands])
                                )
                            union_islands = []
                            break

                        for isl in exact_islands:
                            if not isl.island.tag:
                                continue
                            if union_islands[compare_index].compare(isl, threshold):
                                isl.island.tag = False
                                union_islands.append(isl)
                        compare_index += 1
        islands_group.extend(single_islands)
        return islands_group

    def __iter__(self) -> typing.Iterator[AdvIsland]:
        return iter(self.islands)

    def __getitem__(self, idx) -> AdvIsland:
        return self.islands[idx]
