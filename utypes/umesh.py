# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
import copy
import bmesh
import typing  # noqa
import mathutils

import contextlib
from collections import defaultdict
from math import pi
from ctypes import byref

from bmesh.types import BMFace, BMEdge, BMLoop

from .. import utils

USE_GENERIC_UV_SYNC = hasattr(bmesh.types.BMesh, "uv_select_sync_valid")



class UMesh:
    def __init__(self, bm, obj, is_edit_bm=True, verify_uv=True):
        self.bm: bmesh.types.BMesh = bm
        self.obj: bpy.types.Object = obj
        self.elem_mode = utils.NoInit()
        self.uv: bmesh.types.BMLayerItem = bm.loops.layers.uv.verify() if verify_uv else None
        self.is_edit_bm: bool = is_edit_bm

        # NOTE: Do not reset the tag after an update. Some operators check it after an update.
        self.update_tag: bool = True
        self.sync: bool = utils.sync()
        self._sync_invalidate: bool = False  # Need for 3D operators
        self.value: float | int | utils.NoInit | None = utils.NoInit()  # Value for different purposes.
        self.other = utils.NoInit()
        self._aspect: float = 1.0
        self.sequence: list[BMFace | BMEdge | BMLoop] | list["AdvIsland"] | typing.Any = []  # noqa
        self._c_bm_p = None  # noqa
        self._c_umesh: "btypes.c_UMesh | None" = None  # noqa

    def update(self, force=False):
        if not self.update_tag:
            return False
        if self.is_edit_bm:
            bmesh.update_edit_mesh(self.obj.data, loop_triangles=force, destructive=force)
        else:
            self.bm.to_mesh(self.obj.data)
        return True

    @property
    def aspect(self):
        return self._aspect

    @aspect.setter
    def aspect(self, val: float):
        self._aspect = val
        if self._c_umesh:
            self._c_umesh.aspect = val

    @property
    def c_bm_p(self):
        if self._c_bm_p:
            return self._c_bm_p

        from .. import btypes
        self._c_bm_p = btypes.PyBMesh.from_address(id(self.bm)).bm
        return self._c_bm_p

    @property
    def c_umesh(self):
        if self._c_umesh:
            self._c_umesh.update_offsets(self)
            return self._c_umesh

        if self.elem_mode == "VERT":
            elem_mode_int = 0
        elif self.elem_mode == "EDGE":
            elem_mode_int = 1
        else:
            elem_mode_int = 2

        from .. import btypes
        if self.uv:
            uv_offset = btypes.BPy_BMLayerItem.get_uv_offset(self.uv)
            pn, vs, es = self.c_bm_p.contents.ldata.get_pin_and_select_offsets(self.uv.name)
        else:
            uv_offset = pn = vs = es = -1

        self._c_umesh = btypes.c_UMesh(
            self.c_bm_p,
            uv_offset,
            pn,
            self.aspect,
            self.sync,
            self.sync_valid,
            b'',
            elem_mode_int,
            vs,
            es
        )
        return self._c_umesh

    def free(self, force=False):
        if force or not self.is_edit_bm:
            self.bm.free()

    @property
    def sync_valid(self):
        if self._sync_invalidate:
            return False
        return getattr(self.bm, "uv_select_sync_valid", False)

    @sync_valid.setter
    def sync_valid(self, state: bool):
        if hasattr(self.bm, "uv_select_sync_valid"):
            self.bm.uv_select_sync_valid = state

    def sync_from_mesh_if_needed(self, sticky=""):
        if USE_GENERIC_UV_SYNC:
            if not self.bm.uv_select_sync_valid:
                if sticky:
                    self.bm.uv_select_sync_from_mesh(sticky_select_mode=sticky)  # noqa
                else:
                    self.bm.uv_select_sync_from_mesh()

    def mesh_to_bmesh(self):
        bm = bmesh.from_edit_mesh(self.obj.data)
        self.bm = bm
        self.uv = bm.loops.layers.uv.verify()

    def ensure(self, face=True, edge=False, vert=False):
        if face:
            self.bm.faces.ensure_lookup_table()
        if edge:
            self.bm.edges.ensure_lookup_table()
        if vert:
            self.bm.verts.ensure_lookup_table()

    def check_uniform_scale(self, report=None, threshold=0.01) -> "mathutils.Vector | None":
        _, _, scale = self.obj.matrix_world.decompose()
        if not utils.umath.vec_isclose_to_uniform(scale, threshold):
            if report:
                report(
                    {"WARNING"},
                    f"The {self.obj.name!r} hasn't applied scale: X={scale.x:.4f}, Y={scale.y:.4f}, Z={scale.z:.4f}",
                )
            return scale
        return None

    def check_faces_exist(self, report=None):
        if not self.bm.faces:
            if report:
                report({"WARNING"}, f"Object {self.obj.name} has no faces")
            return False
        return True

    @property
    def is_full_face_selected(self):
        c_bm = self.c_umesh.bm.contents
        if c_bm.totfacesel:
            return c_bm.totfacesel == c_bm.totface
        return False


    @property
    def is_full_face_selected_for_avoid_force_explicit_check(self):
        """In Vertex and Edge modes, BMFace.uv_select can be False and BMFace.select can be True.
        This check avoids problems with such behavior by forcing explicit checking of UV selection tags.
        """
        return (
            self.is_full_face_selected
            and self.sync
            and (not self.sync_valid or self.elem_mode == "FACE")
        )

    @property
    def is_full_face_deselected(self):
        return self.c_bm_p.contents.totfacesel == 0

    @property
    def is_full_edge_selected(self):
        c_bm = self.c_bm_p.contents
        if c_bm.totedgesel:
            return c_bm.totedgesel == c_bm.totedge
        return False

    @property
    def is_full_edge_deselected(self):
        c_bm = self.c_bm_p.contents
        return c_bm.totedgesel == 0

    @property
    def is_full_vert_selected(self):
        c_bm = self.c_bm_p.contents
        if c_bm.totvertsel:
            return c_bm.totvertsel == c_bm.totvert
        return False

    @property
    def is_full_vert_deselected(self):
        c_bm = self.c_bm_p.contents
        return c_bm.totvertsel == 0

    @property
    def total_vert_sel(self):
        c_bm = self.c_bm_p.contents
        return c_bm.totvertsel

    @property
    def total_edge_sel(self):
        c_bm = self.c_bm_p.contents
        return c_bm.totedgesel

    @property
    def total_face_sel(self):
        c_bm = self.c_bm_p.contents
        return c_bm.totfacesel

    @property
    def total_corners(self):
        c_bm = self.c_bm_p.contents
        return c_bm.totloop

    if USE_GENERIC_UV_SYNC:

        def has_selected_uv_faces(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_selected_uv_faces(byref(self.c_umesh))

            if not self.total_face_sel:
                return False

            if self.sync:
                if not self.sync_valid:
                    return bool(self.total_face_sel)
                if self.is_full_face_selected:
                    return any(f.uv_select for f in self.bm.faces)
                return any(f.uv_select for f in self.bm.faces if not f.hide)
            else:
                if self.is_full_face_selected:
                    return any(f.uv_select for f in self.bm.faces)
                else:
                    return any(f.uv_select for f in self.bm.faces if f.select)

    else:

        def has_selected_uv_faces(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_selected_uv_faces(byref(self.c_umesh))

            if not self.total_face_sel:
                return False

            if self.sync:
                return bool(self.total_face_sel)

            uv = self.uv
            if self.is_full_face_selected:
                if bpy.context.tool_settings.uv_select_mode == "EDGE":
                    return any(all(crn[uv].select_edge for crn in f.loops) for f in self.bm.faces)
                return any(all(crn[uv].select for crn in f.loops) for f in self.bm.faces)
            else:
                if bpy.context.tool_settings.uv_select_mode == "EDGE":
                    return any(
                        all(crn[uv].select_edge for crn in f.loops) and f.select
                        for f in self.bm.faces
                    )
                return any(
                    all(crn[uv].select for crn in f.loops) and f.select for f in self.bm.faces
                )

    if USE_GENERIC_UV_SYNC:

        def has_selected_uv_edges(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_selected_uv_edges(byref(self.c_umesh))

            if self.sync:
                if not self.total_edge_sel:
                    return False
                elif self.total_face_sel and (self.elem_mode == "FACE" or not self.sync_valid):
                    return True
                else:
                    for e in self.bm.edges:
                        if e.select:
                            for crn in getattr(e, "link_loops", ()):
                                if not crn.face.hide:
                                    return True
                    return False

            if not self.total_face_sel:
                return False

            if self.is_full_face_selected:
                return any(any(crn.uv_select_edge for crn in f.loops) for f in self.bm.faces)
            return any(
                any(crn.uv_select_edge for crn in f.loops) for f in self.bm.faces if f.select
            )

    else:

        def has_selected_uv_edges(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_selected_uv_edges(byref(self.c_umesh))

            if self.sync:
                if not self.total_edge_sel:
                    return False
                elif self.total_face_sel:
                    return True
                else:
                    for f in self.bm.faces:
                        if not f.hide:
                            for e in f.edges:
                                if e.select:
                                    return True
                    return False
            if not self.total_face_sel:
                return False
            uv = self.uv
            if self.is_full_face_selected:
                return any(any(crn[uv].select_edge for crn in f.loops) for f in self.bm.faces)
            return any(
                f.select and any(crn[uv].select_edge for crn in f.loops) for f in self.bm.faces
            )

    if USE_GENERIC_UV_SYNC:
        # TODO: Fix Select OT. Selected verts in edge mode without selected edges (fix that)
        def has_selected_uv_verts(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_selected_uv_verts(byref(self.c_umesh))

            if self.sync:
                if not self.total_vert_sel:
                    return False
                elif self.total_face_sel:
                    return True
                else:
                    for v in self.bm.verts:
                        if v.select:
                            for crn in getattr(v, "link_loops", ()):
                                if not crn.face.hide:
                                    return True
                    return False

            if not self.total_face_sel:
                return False

            if self.is_full_face_selected:
                return any(any(crn.uv_select_vert for crn in f.loops) for f in self.bm.faces)
            return any(
                any(crn.uv_select_vert for crn in f.loops) for f in self.bm.faces if f.select
            )

    else:

        def has_selected_uv_verts(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_selected_uv_verts(byref(self.c_umesh))

            if self.sync:
                if not self.total_vert_sel:
                    return False
                elif self.total_face_sel:
                    return True
                else:
                    for f in self.bm.faces:
                        if not f.hide:
                            for v in f.verts:
                                if v.select:
                                    return True
                    return False
            if not self.total_face_sel:
                return False
            uv = self.uv
            if self.is_full_face_selected:
                return any(any(crn[uv].select for crn in f.loops) for f in self.bm.faces)
            return any(f.select and any(crn[uv].select for crn in f.loops) for f in self.bm.faces)

    def has_partial_selected_3d_edges(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            return fastapi.FastAPI.lib.UMesh_has_partial_selected_3d_edges(byref(self.c_umesh))

        assert self.sync
        if self.is_full_edge_selected or self.is_full_edge_deselected:
            return False
        return any(not e.select for e in self.bm.edges if not e.hide)

    def has_partial_selected_uv_faces(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            return fastapi.FastAPI.lib.UMesh_has_partial_selected_uv_faces(byref(self.c_umesh))

        if self.sync:
            if (
                self.is_full_face_deselected
                or self.is_full_face_selected_for_avoid_force_explicit_check
            ):
                return False
        else:
            if self.is_full_face_deselected:
                return False

        faces = utils.calc_visible_uv_faces_iter(self)
        face_select_get = utils.face_select_get_func(self)
        return not utils.all_equal(faces, face_select_get)

    def has_partial_selected_uv_edges(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            return fastapi.FastAPI.lib.UMesh_has_partial_selected_uv_edges(byref(self.c_umesh))

        if self.sync:
            if (
                self.is_full_edge_deselected
                or self.is_full_face_selected_for_avoid_force_explicit_check
            ):
                return False
        else:
            if self.is_full_face_deselected:
                return False

        corners = utils.calc_visible_uv_corners_iter(self)
        edge_select_get = utils.edge_select_get_func(self)
        return not utils.all_equal(corners, edge_select_get)

    def has_partial_selected_uv_verts(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            return fastapi.FastAPI.lib.UMesh_has_partial_selected_uv_verts(byref(self.c_umesh))

        if self.sync:
            if (self.is_full_vert_deselected
                or self.is_full_face_selected_for_avoid_force_explicit_check):
                return False
        else:
            if self.is_full_face_deselected:
                return False

        corners = utils.calc_visible_uv_corners_iter(self)
        vert_select_get = utils.vert_select_get_func(self)
        return not utils.all_equal(corners, vert_select_get)

    if USE_GENERIC_UV_SYNC:

        def has_full_selected_uv_faces(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_full_selected_uv_faces(byref(self.c_umesh))

            if self.is_full_face_deselected:
                return False

            if self.sync:
                if self.is_full_face_selected_for_avoid_force_explicit_check:
                    return True
                else:
                    if not self.sync_valid:
                        if self.is_full_face_selected:
                            return True
                        return all(f.select for f in self.bm.faces if not f.hide)
                    else:
                        if self.is_full_face_selected:
                            return all(f.uv_select for f in self.bm.faces)
                        return all(f.uv_select for f in self.bm.faces if not f.hide)
            else:
                if self.is_full_face_selected:
                    return all(f.uv_select for f in self.bm.faces)
                return all(f.uv_select and f.select for f in self.bm.faces)

    else:

        def has_full_selected_uv_faces(self) -> bool:
            from .. import fastapi
            if fastapi.FastAPI.lib:
                return fastapi.FastAPI.lib.UMesh_has_full_selected_uv_faces(byref(self.c_umesh))

            if self.is_full_face_deselected:
                return False

            if self.sync:
                if self.is_full_face_selected:
                    return True
                return all(f.select for f in self.bm.faces if not f.hide)

            uv = self.uv
            if bpy.context.tool_settings.uv_select_mode == "EDGE":
                if self.is_full_face_selected:
                    return all(all(crn[uv].select_edge for crn in f.loops) for f in self.bm.faces)
                return all(
                    all(crn[uv].select_edge for crn in f.loops) and f.select for f in self.bm.faces
                )
            else:
                if self.is_full_face_selected:
                    return all(all(crn[uv].select for crn in f.loops) for f in self.bm.faces)
                return all(
                    all(crn[uv].select for crn in f.loops) and f.select for f in self.bm.faces
                )

    def has_visible_uv_faces(self) -> bool:
        from .. import fastapi
        if fastapi.FastAPI.lib:
            return fastapi.FastAPI.lib.UMesh_has_visible_uv_faces(byref(self.c_umesh))

        if self.total_face_sel:
            return True
        if self.sync:
            return any(not f.hide for f in self.bm.faces)
        return False

    @property
    def smooth_angle(self):
        if hasattr(self.obj.data, "use_auto_smooth"):
            if self.obj.data.use_auto_smooth:
                return self.obj.data.auto_smooth_angle  # noqa
        else:
            for mod in self.obj.modifiers:
                if isinstance(mod, bpy.types.NodesModifier) and "Smooth by Angle" in mod.name:
                    if not (mod.show_in_editmode and mod.show_viewport):
                        continue

                    gn_mod = utils.GN(mod, print_missed_socket=True)
                    if "Input_1" in gn_mod:
                        value = gn_mod["Input_1"]
                        if isinstance(value, float):
                            return value
                    break
        return pi

    @property
    def has_uv(self):
        return bool(self.bm.loops.layers.uv)


    def set_tag_by_visible_corners(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            fastapi.FastAPI.lib.set_tag_by_visible_corners(byref(self.c_umesh))
            return

        corners = (_crn for f in self.bm.faces for _crn in f.loops)
        if self.sync:
            if self.is_full_face_selected:
                for crn in corners:
                    crn.tag = True
            else:
                for f in self.bm.faces:
                    h_tag = not f.hide
                    for crn in f.loops:
                        crn.tag = h_tag
        else:
            if self.is_full_face_deselected:
                for crn in corners:
                    crn.tag = False
            else:
                for f in self.bm.faces:
                    s_tag = f.select
                    for crn in f.loops:
                        crn.tag = s_tag

    if USE_GENERIC_UV_SYNC:

        def tag_selected_corners(self, both=False):
            corners = (_crn for f in self.bm.faces for _crn in f.loops)
            if self.sync:
                assert not both  # TODO: Check this for quicksnap
                if self.is_full_face_selected_for_avoid_force_explicit_check:
                    for crn in corners:
                        crn.tag = True
                elif not self.sync_valid:
                    for f in self.bm.faces:
                        if f.hide:
                            for crn in f.loops:
                                crn.tag = False
                        else:
                            for crn in f.loops:
                                crn.tag = crn.edge.select
                else:
                    if self.elem_mode == "FACE":
                        for f in self.bm.faces:
                            if f.uv_select and not f.hide:
                                for crn in f.loops:
                                    crn.tag = True
                            else:
                                for crn in f.loops:
                                    crn.tag = False
                    else:
                        for f in self.bm.faces:
                            if f.hide:
                                for crn in f.loops:
                                    crn.tag = False
                            else:
                                for crn in f.loops:
                                    crn.tag = crn.uv_select_edge
            else:
                if self.is_full_face_deselected:
                    for crn in corners:
                        crn.tag = False
                else:
                    if both:
                        for f in self.bm.faces:
                            if f.select:
                                for crn in f.loops:
                                    crn.tag = crn.uv_select_vert
                            else:
                                for crn in f.loops:
                                    crn.tag = False
                    else:
                        for f in self.bm.faces:
                            if f.select:
                                for crn in f.loops:
                                    crn.tag = crn.uv_select_edge
                            else:
                                for crn in f.loops:
                                    crn.tag = False

    else:

        def tag_selected_corners(self, both=False):
            corners = (_crn for f in self.bm.faces for _crn in f.loops)
            if self.sync:
                if self.is_full_face_selected:
                    for crn in corners:
                        crn.tag = True
                else:
                    if self.elem_mode == "FACE":
                        if self.is_full_face_deselected:
                            for crn in corners:
                                crn.tag = False
                            return

                        for f in self.bm.faces:
                            state = f.select
                            for crn in f.loops:
                                crn.tag = state
                    else:
                        for f in self.bm.faces:
                            if f.hide:
                                for crn in f.loops:
                                    crn.tag = False
                            else:
                                for crn in f.loops:
                                    crn.tag = crn.edge.select
            else:
                if self.is_full_face_deselected:
                    for crn in corners:
                        crn.tag = False
                else:
                    uv = self.uv
                    if both:
                        for f in self.bm.faces:
                            if f.select:
                                for crn in f.loops:
                                    crn_uv = crn[uv]
                                    crn.tag = crn_uv.select or crn_uv.select_edge
                            else:
                                for crn in f.loops:
                                    crn.tag = False
                    else:
                        for f in self.bm.faces:
                            if f.select:
                                for crn in f.loops:
                                    crn.tag = crn[uv].select_edge
                            else:
                                for crn in f.loops:
                                    crn.tag = False


    def set_corners_tag(self, state=True):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            fastapi.FastAPI.lib.UMesh_set_corners_tag(byref(self.c_umesh), state)
            return

        if state:
            for f in self.bm.faces:
                for crn in f.loops:
                    crn.tag = True
        else:
            for f in self.bm.faces:
                for crn in f.loops:
                    crn.tag = False

    def set_faces_tag(self, state=True):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            fastapi.FastAPI.lib.UMesh_set_faces_tag(byref(self.c_umesh), state)
            return

        if state:
            for f in self.bm.faces:
                f.tag = True
        else:
            for f in self.bm.faces:
                f.tag = False

    def set_visible_faces_tag(self):
        from .. import fastapi
        if fastapi.FastAPI.lib:
            fastapi.FastAPI.lib.UMesh_set_visible_faces_tag(byref(self.c_umesh))
            return

        if self.is_full_face_selected:
            for face in self.bm.faces:
                face.tag = True
        else:
            if self.sync:
                for face in self.bm.faces:
                    face.tag = not face.hide
            else:
                for face in self.bm.faces:
                    face.tag = face.select

    if USE_GENERIC_UV_SYNC:
        def set_selected_faces_tag(self):
            from .. import fastapi
            if fastapi.FastAPI.lib:
                fastapi.FastAPI.lib.UMesh_set_selected_faces_tag(byref(self.c_umesh))
                return

            if self.is_full_face_selected:
                if self.sync and not self.sync_valid:
                    for face in self.bm.faces:
                        face.tag = True
                else:
                    for face in self.bm.faces:
                        face.tag = face.uv_select
                return

            if self.sync:
                if self.sync_valid:
                    for face in self.bm.faces:
                        face.tag = face.uv_select and not face.hide
                else:
                    for face in self.bm.faces:
                        face.tag = face.select
            else:
                for face in self.bm.faces:
                    face.tag = face.select and face.uv_select
    else:
        def set_selected_faces_tag(self):
            from .. import fastapi
            if fastapi.FastAPI.lib:
                fastapi.FastAPI.lib.UMesh_set_selected_faces_tag(byref(self.c_umesh))
                return

            # TODO: Use face_select_get (with visible) func.
            uv = self.uv
            if self.is_full_face_selected:
                if self.sync:
                    for face in self.bm.faces:
                        face.tag = True
                    return
                if self.elem_mode == "VERT":
                    for face in self.bm.faces:
                        face.tag = all(crn[uv].select for crn in face.loops)
                else:
                    for face in self.bm.faces:
                        face.tag = all(crn[uv].select_edge for crn in face.loops)
                return

            if self.sync:
                for face in self.bm.faces:
                    face.tag = face.select
                return
            if self.elem_mode == "VERT":
                for face in self.bm.faces:
                    face.tag = all(crn[uv].select for crn in face.loops) and face.select
            else:
                for face in self.bm.faces:
                    face.tag = all(crn[uv].select_edge for crn in face.loops) and face.select

    if USE_GENERIC_UV_SYNC:
        def set_non_selected_faces_tag(self):
            from .. import fastapi
            if fastapi.FastAPI.lib:
                fastapi.FastAPI.lib.UMesh_set_non_selected_faces_tag(byref(self.c_umesh))
                return

            if self.sync:
                if self.is_full_face_deselected:
                    for face in self.bm.faces:
                        face.tag = not face.hide
                    return
                if self.sync_valid:
                    for face in self.bm.faces:
                        face.tag = not (face.uv_select or face.hide)
                else:
                    for face in self.bm.faces:
                        face.tag = not (face.select or face.hide)
            else:
                if self.is_full_face_selected:
                    for face in self.bm.faces:
                        face.tag = not face.uv_select
                else:
                    for face in self.bm.faces:
                        face.tag = not face.uv_select and face.select

    else:
        def set_non_selected_faces_tag(self):
            from .. import fastapi
            if fastapi.FastAPI.lib:
                fastapi.FastAPI.lib.UMesh_set_non_selected_faces_tag(byref(self.c_umesh))
                return

            if self.sync:
                if self.is_full_face_deselected:
                    for face in self.bm.faces:
                        face.tag = not face.hide
                    return

                for face in self.bm.faces:
                    face.tag = not (face.select or face.hide)
            else:
                uv = self.uv
                if self.elem_mode == "VERT":
                    for face in self.bm.faces:
                        face.tag = not all(l[uv].select for l in face.loops) and face.select
                else:
                    for face in self.bm.faces:
                        face.tag = (
                                not all(l[uv].select_edge for l in face.loops) and face.select
                        )


    def verify_uv(self):
        layers_uv = self.bm.loops.layers.uv
        if not layers_uv:
            self.uv = layers_uv.new("UVMap")
        else:
            self.uv = self.bm.loops.layers.uv.verify()

    @contextlib.contextmanager
    def temp_override_mode(self, mode: str = "FACE"):
        saved_mode = self.bm.select_mode
        try:
            self.bm.select_mode = {mode}
            yield
        finally:
            self.bm.select_mode = saved_mode

    def __hash__(self):
        return hash(self.bm)

    def __del__(self):
        if not self.is_edit_bm:
            self.bm.free()


class UMeshes:
    def __init__(self, umeshes=None, *, report=None):
        if umeshes is None:
            self._umeshes_default_meshes_getter()
        else:
            self.umeshes: list[UMesh] = umeshes
        self.report_obj = report
        self.sync: bool = utils.sync()
        # TODO: Remove `Island Mode` and replace with `Face`, for avoid confusions.
        self._elem_mode: typing.Literal["VERT", "EDGE", "FACE", "ISLAND"] = self._elem_mode_init()
        self.is_edit_mode = bpy.context.mode == "EDIT_MESH"

    def report(self, info_type={"INFO"}, info="No uv for manipulate"):  # noqa
        if self.report_obj is None:
            print(info_type, info)
            return
        self.report_obj(info_type, info)

    # TODO: Make parameters only kw
    def update(self, force=False, info_type: str | set[str] = "INFO", info: str = "No uv for manipulate"):  # fmt: skip
        if sum(umesh.update(force=force) for umesh in self.umeshes):
            return {"FINISHED"}
        if info:
            if isinstance(info_type, str):
                self.report({info_type}, info)
            else:
                self.report(info_type, info)
        return {"CANCELLED"}

    def silent_update(self):
        for umesh in self:
            umesh.update()

    @property
    def update_tag(self):
        return any(umesh.update_tag for umesh in self)

    @update_tag.setter
    def update_tag(self, value):
        for umesh in self:
            umesh.update_tag = value

    @property
    def elem_mode(self):
        return self._elem_mode

    @elem_mode.setter
    def elem_mode(self, mode: typing.Literal["VERT", "EDGE", "FACE"]):
        if self._elem_mode != mode:
            self._elem_mode = mode
            if self.sync:
                utils.set_select_mode_mesh(mode)  # noqa
                for umesh in self:
                    umesh.bm.select_mode = {mode}  # TODO: Check without this.
            else:
                utils.set_select_mode_uv(mode)

            for umesh in self.umeshes:
                umesh.elem_mode = mode
                umesh.update_tag = True

                c_umesh = umesh._c_umesh  # noqa
                if c_umesh is not None:
                    if self.elem_mode == "VERT":
                        c_umesh.elem_mode = 0
                    elif self.elem_mode == "EDGE":
                        c_umesh.elem_mode = 1
                    else:
                        c_umesh.elem_mode = 2


    def _elem_mode_init(self):
        mode = utils.get_select_mode_mesh() if self.sync else utils.get_select_mode_uv()
        for umesh in self.umeshes:
            umesh.elem_mode = mode
        return mode

    def ensure(self, face=True, edge=False, vert=False):
        for umesh in self.umeshes:
            umesh.ensure(face, edge, vert)

    if USE_GENERIC_UV_SYNC:

        def deselect_all_elem(self):
            for umesh in self:
                if umesh.is_full_vert_deselected:
                    continue

                if self.sync:
                    if self._elem_mode == "FACE":
                        if umesh.is_full_face_deselected:
                            continue

                        umesh.update_tag = True
                        if umesh.sync_valid:
                            umesh.bm.uv_select_foreach_set_from_mesh(False, faces=umesh.bm.faces)
                            umesh.bm.uv_select_sync_to_mesh()
                        else:
                            for f in umesh.bm.faces:
                                f.select = False
                    else:
                        umesh.update_tag = True
                        if umesh.sync_valid:
                            umesh.bm.uv_select_foreach_set_from_mesh(False, faces=umesh.bm.faces)
                            umesh.bm.uv_select_sync_to_mesh()
                        else:
                            for v in umesh.bm.verts:
                                v.select = False
                else:
                    selected_corners = utils.calc_selected_uv_vert(umesh)
                    if selected_corners:
                        umesh.update_tag = True
                        for crn in selected_corners:
                            crn.face.uv_select = False
                            crn.uv_select_vert = False
                            crn.uv_select_edge = False

    else:

        def deselect_all_elem(self):
            for umesh in self:
                if umesh.is_full_vert_deselected:
                    continue

                if self.sync:
                    if self._elem_mode == "FACE":
                        if umesh.is_full_face_deselected:
                            continue
                        umesh.update_tag = True
                        for f in umesh.bm.faces:
                            f.select = False
                    else:
                        umesh.update_tag = True
                        for v in umesh.bm.verts:
                            v.select = False
                else:
                    selected_corners = utils.calc_selected_uv_vert(umesh)
                    if selected_corners:
                        uv = umesh.uv
                        umesh.update_tag = True
                        for crn in selected_corners:
                            crn_uv = crn[uv]
                            crn_uv.select = False
                            crn_uv.select_edge = False

    def verify_uv(self):
        for umesh in self:
            umesh.verify_uv()

    @staticmethod
    def loop_for_object_mode_processing(without_selection=True):
        assert bpy.context.mode == "EDIT_MESH"
        active = bpy.context.active_object
        selected_objects = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]

        bpy.ops.object.mode_set(mode="OBJECT", toggle=False)
        if without_selection:
            for obj in selected_objects:
                yield obj
        else:
            for obj in reversed(bpy.context.selected_objects):
                obj.select_set(False)

            for obj in selected_objects:
                bpy.context.view_layer.objects.active = obj
                obj.select_set(True)
                yield obj
                obj.select_set(False)

            for obj in selected_objects:
                obj.select_set(True)
        if not without_selection:
            bpy.context.view_layer.objects.active = active
        bpy.ops.object.mode_set(mode="EDIT", toggle=False)

    def set_sync(self, state=True):
        for umesh in self:
            umesh.sync = state

            c_umesh = umesh._c_umesh  # noqa
            if c_umesh is not None:
                c_umesh.sync = state

        self.sync = state
        self.elem_mode = utils.get_select_mode_mesh() if state else utils.get_select_mode_uv()

    def sync_invalidate(self):
        for umesh in self:
            umesh._sync_invalidate = True

            c_umesh = umesh._c_umesh  # noqa
            if c_umesh is not None:
                c_umesh.sync_valid = False

    def active_to_first(self):
        active_obj = bpy.context.active_object
        for idx, umesh in enumerate(self.umeshes):
            if umesh.obj == active_obj:
                if idx != 0:
                    self.umeshes[0], self.umeshes[idx] = self.umeshes[idx], self.umeshes[0]
                return True
        return False

    def fix_context(self):
        """If umesh without polygons, then it is not in the list. Set the first umesh with polygons as active,
        so that the context of default operators (bpy.ops.uv) works correctly.
        But it doesn't help when the operator is called via keymap.
        NOTE: Use after `UMeshes.tag_update = False`
        """
        if self.umeshes:
            active_obj = bpy.context.active_object
            for umesh in self.umeshes:
                if umesh.obj == active_obj:
                    if umesh.total_corners:
                        return True
                    break

            for umesh in self.umeshes:
                if umesh.total_corners:
                    bpy.context.view_layer.objects.active = umesh.obj
                    umesh.update_tag = True
                    return True
        return False

    def free(self, force=False):
        """self.umeshes save refs in init in OT classes, so it's necessary to free memory"""
        for umesh in self:
            umesh.free(force)

    def _umeshes_default_meshes_getter(self):
        """Get selected mesh objects with uv and polygons."""
        bmeshes = []
        if bpy.context.mode == "EDIT_MESH":
            for obj in bpy.context.objects_in_mode_unique_data:
                if obj.data.uv_layers:
                    bm = bmesh.from_edit_mesh(obj.data)
                    if bm.faces:
                        bmeshes.append(UMesh(bm, obj))
        else:
            data_and_objects: defaultdict[bpy.types.Mesh, list[bpy.types.Object]] = defaultdict(list)  # fmt: skip

            for obj in bpy.context.selected_objects:
                if obj.type == "MESH" and obj.data.uv_layers and obj.data.polygons:
                    data_and_objects[obj.data].append(obj)

            for data, objs in data_and_objects.items():
                bm = bmesh.new()
                bm.from_mesh(data)
                bmeshes.append(UMesh(bm, objs[0], False))
        self.umeshes = bmeshes

    @classmethod
    def view_layer_context_unselected_with_uv(cls):
        """Get unselected (not object.select_get()), visible meshes, with faces and with uv.
        Need for AdjustScale in object mode.
        """
        visible_objects = []
        area = bpy.context.area
        if area.type == "VIEW_3D" and not area.spaces.active.local_view:
            for obj in bpy.context.view_layer.objects:
                if obj.select_get() and not obj.visible_get():
                    continue
                if (obj.type == "MESH") and obj.data.polygons and obj.data.uv_layers:
                    visible_objects.append(obj)
        else:
            depsgraph = bpy.context.evaluated_depsgraph_get()
            spaces = (area.spaces.active for area in utils.get_areas_by_type("VIEW_3D"))
            for obj in bpy.context.view_layer.objects:
                if (
                    (not obj.select_get())
                    and (obj.type == "MESH")
                    and obj.data.polygons
                    and obj.data.uv_layers
                ):
                    if spaces:
                        if any(
                            obj.evaluated_get(depsgraph).visible_in_viewport_get(space)
                            for space in spaces
                        ):
                            visible_objects.append(obj)
                    else:
                        visible_objects.append(obj)

        data_and_objects: defaultdict[bpy.types.Mesh, list[bpy.types.Object]] = defaultdict(list)

        for obj in visible_objects:
            data_and_objects[obj.data].append(obj)

        bmeshes = []
        for data, obj in data_and_objects.items():
            bm = bmesh.new()
            bm.from_mesh(data)
            obj.sort(key=lambda a: a.name)
            bmeshes.append(UMesh(bm, obj[0], False))
        return cls(bmeshes)

    @classmethod
    def calc_all_objects_in_file(cls, verify_uv=True):
        bmeshes = []
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                if obj.mode == "EDIT":
                    bm = bmesh.from_edit_mesh(obj.data)
                    bmeshes.append(UMesh(bm, obj, verify_uv=verify_uv))
                else:
                    bm = bmesh.new()
                    bm.from_mesh(obj.data)
                    bmeshes.append(UMesh(bm, obj, False, verify_uv=verify_uv))
        return cls(bmeshes)

    @classmethod
    def calc_with_no_uv(cls, report=None, verify_uv=True):
        """Get umeshes with/without uv but with faces"""
        bmeshes = []
        if bpy.context.mode == "EDIT_MESH":
            for obj in bpy.context.objects_in_mode_unique_data:
                bm = bmesh.from_edit_mesh(obj.data)
                if bm.faces:
                    bmeshes.append(UMesh(bm, obj, verify_uv=verify_uv))
        else:
            data_and_objects: defaultdict[bpy.types.Mesh, list[bpy.types.Object]] = defaultdict(list)  # fmt: skip

            for obj in bpy.context.selected_objects:
                if obj.type == "MESH" and obj.data.polygons:
                    data_and_objects[obj.data].append(obj)

            for data, objs in data_and_objects.items():
                bm = bmesh.new()
                bm.from_mesh(data)
                objs.sort(key=lambda a: a.name)
                bmeshes.append(UMesh(bm, objs[0], False, verify_uv))
        return cls(bmeshes, report=report)

    @classmethod
    def from_objects(cls, objects, report=None, verify_uv=True):
        bmeshes = []
        is_edit = bpy.context.mode == "EDIT_MESH"
        for obj in objects:
            if is_edit:
                bm = bmesh.from_edit_mesh(obj.data)
            else:
                bm = bmesh.new()
                bm.from_mesh(obj.data)

            bmeshes.append(UMesh(bm, obj, verify_uv=verify_uv, is_edit_bm=is_edit)),
        return cls(bmeshes, report=report)

    def calc_aspect_ratio(self, from_mesh):
        if from_mesh:
            for umesh in self:
                umesh.aspect = utils.get_aspect_ratio(umesh)
        else:
            for umesh in self:
                umesh.aspect = utils.get_aspect_ratio()

    @classmethod
    def calc_with_no_uv_and_no_faces(cls, report=None, verify_uv=True):
        """Get unique umeshes without uv and without faces"""
        umeshes = []
        if bpy.context.mode == "EDIT_MESH":
            for obj in bpy.context.objects_in_mode_unique_data:
                bm = bmesh.from_edit_mesh(obj.data)
                umeshes.append(UMesh(bm, obj, verify_uv=verify_uv))
        else:
            data_and_objects: defaultdict[bpy.types.Mesh, list[bpy.types.Object]] = defaultdict(
                list
            )

            for obj in bpy.context.selected_objects:
                if obj.type == "MESH":
                    data_and_objects[obj.data].append(obj)

            for data, objs in data_and_objects.items():
                bm = bmesh.new()
                bm.from_mesh(data)
                objs.sort(key=lambda a: a.name)
                umeshes.append(UMesh(bm, objs[0], False, verify_uv))
        return cls(umeshes, report=report)

    def filter_by_selected_mesh_verts(self):
        for umesh in reversed(self.umeshes):
            if umesh.is_full_vert_deselected:
                self.umeshes.remove(umesh)

    def filter_by_selected_mesh_edges(self):
        for umesh in reversed(self.umeshes):
            if umesh.is_full_edge_deselected:
                self.umeshes.remove(umesh)

    def filter_by_selected_mesh_faces(self):
        for umesh in reversed(self.umeshes):
            if umesh.is_full_face_deselected:
                self.umeshes.remove(umesh)

    def filter_by_selected_uv_verts(self) -> None:
        selected = []
        for umesh in self:
            if umesh.has_selected_uv_verts():
                selected.append(umesh)
        self.umeshes = selected

    def filter_by_selected_uv_edges(self) -> None:
        selected = []
        for umesh in self:
            if umesh.has_selected_uv_edges():
                selected.append(umesh)
        self.umeshes = selected

    def filter_by_selected_uv_faces(self) -> None:
        selected = []
        for umesh in self:
            if umesh.has_selected_uv_faces():
                selected.append(umesh)
        self.umeshes = selected

    def filter_by_selected_uv_by_context(self) -> None:
        if self.elem_mode == "VERT":
            self.filter_by_selected_uv_verts()
        elif self.elem_mode == "EDGE":
            self.filter_by_selected_uv_edges()
        else:
            self.filter_by_selected_uv_faces()

    def filtered_by_selected_and_visible_uv_by_context(self):
        if self.elem_mode == "VERT":
            return self.filtered_by_selected_and_visible_uv_verts()
        elif self.elem_mode == "EDGE":
            return self.filtered_by_selected_and_visible_uv_edges()
        else:
            return self.filtered_by_selected_and_visible_uv_faces()

    def filter_by_partial_selected_uv_elem_by_mode(self) -> None:
        for umesh in reversed(self):
            if self.elem_mode == "VERT":
                if not umesh.has_partial_selected_uv_verts():
                    self.umeshes.remove(umesh)
            elif self.elem_mode == "EDGE":
                if not umesh.has_partial_selected_uv_edges():
                    self.umeshes.remove(umesh)
            else:
                if not umesh.has_partial_selected_uv_faces():
                    self.umeshes.remove(umesh)

    def filter_by_partial_selected_uv_edges(self) -> None:
        for umesh in reversed(self):
            if not umesh.has_partial_selected_uv_edges():
                self.umeshes.remove(umesh)

    def filter_by_partial_selected_3d_edges(self) -> None:
        for umesh in reversed(self):
            if not umesh.has_partial_selected_3d_edges():
                self.umeshes.remove(umesh)

    def filter_by_partial_selected_uv_faces(self) -> None:
        for umesh in reversed(self):
            if not umesh.has_partial_selected_uv_faces():
                self.umeshes.remove(umesh)

    def filter_by_visible_uv_faces(self) -> None:
        for umesh in reversed(self):
            if not umesh.has_visible_uv_faces():
                self.umeshes.remove(umesh)

    def filtered_by_selected_and_visible_3d_edges(self) -> tuple["UMeshes", "UMeshes"]:
        selected = []
        visible = []
        for umesh in self:
            if umesh.total_edge_sel:
                selected.append(umesh)
            else:
                visible.append(umesh)
        if not selected:
            for umesh2 in reversed(visible):
                if not any(not e.hide for e in umesh2.bm.edges):
                    visible.remove(umesh2)

        u1 = copy.copy(self)
        u2 = copy.copy(self)
        u1.umeshes = selected
        u2.umeshes = visible
        return u1, u2

    def filtered_by_selected_and_visible_uv_verts(self) -> tuple["UMeshes", "UMeshes"]:
        """NOTE: Do not use this in edge mode (and face ???), as there may be cases where 'flush_select' is not called,
        resulting in invisible selected vertices even when all edges are deselected."""
        selected = []
        visible = []
        for umesh in self:
            if umesh.has_selected_uv_verts():
                selected.append(umesh)
            else:
                visible.append(umesh)
        if not selected:
            for umesh2 in reversed(visible):
                if not umesh2.has_visible_uv_faces():
                    visible.remove(umesh2)

        u1 = copy.copy(self)
        u2 = copy.copy(self)
        u1.umeshes = selected
        u2.umeshes = visible
        return u1, u2

    def filtered_by_selected_and_visible_uv_edges(self) -> tuple["UMeshes", "UMeshes"]:
        selected = []
        visible = []
        for umesh in self:
            if umesh.has_selected_uv_edges():
                selected.append(umesh)
            else:
                visible.append(umesh)
        if not selected:
            for umesh2 in reversed(visible):
                if not umesh2.has_visible_uv_faces():
                    visible.remove(umesh2)

        u1 = copy.copy(self)
        u2 = copy.copy(self)
        u1.umeshes = selected
        u2.umeshes = visible
        return u1, u2

    def filtered_by_selected_and_visible_uv_faces(self) -> tuple["UMeshes", "UMeshes"]:
        """Warning: if bmesh has selected faces, non-selected might be without visible faces"""
        selected = []
        visible = []
        for umesh in self:
            if umesh.has_selected_uv_faces():
                selected.append(umesh)
            else:
                visible.append(umesh)
        if not selected:
            for umesh2 in reversed(visible):
                if not umesh2.has_visible_uv_faces():
                    visible.remove(umesh2)

        u1 = copy.copy(self)
        u2 = copy.copy(self)
        u1.umeshes = selected
        u2.umeshes = visible
        return u1, u2

    def filtered_by_selected_and_visible_and_hidden_uv_faces(
        self,
    ) -> tuple["UMeshes", "UMeshes", "UMeshes"]:
        selected = []
        visible = []
        hidden = []

        for umesh in self:
            if umesh.has_selected_uv_faces():
                selected.append(umesh)
            elif umesh.has_visible_uv_faces():
                visible.append(umesh)
            else:
                hidden.append(umesh)

        u1 = copy.copy(self)
        u2 = copy.copy(self)
        u3 = copy.copy(self)
        u1.umeshes = selected
        u2.umeshes = visible
        u3.umeshes = hidden
        return u1, u2, u3

    def filtered_by_selected_uv_faces(self):
        selected = []
        unselect_or_invisible = []
        for umesh in self:
            if umesh.has_selected_uv_faces():
                selected.append(umesh)
            else:
                unselect_or_invisible.append(umesh)
        self.umeshes = selected
        other = copy.copy(self)
        other.umeshes = unselect_or_invisible
        return other


    def filtered_by_uv_exist(self):
        with_uv_map = []
        without_uv_map = []
        for umesh in self:
            if len(umesh.bm.loops.layers.uv):
                with_uv_map.append(umesh)
            else:
                without_uv_map.append(umesh)

        self.umeshes = with_uv_map
        missing = copy.copy(self)
        missing.umeshes = without_uv_map
        return missing

    def __iter__(self) -> typing.Iterator[UMesh]:
        return iter(self.umeshes)

    def __getitem__(self, item) -> UMesh:
        return self.umeshes[item]

    def __len__(self):
        return len(self.umeshes)

    def __bool__(self):
        return bool(self.umeshes)

    def __str__(self):
        return f"UMeshes Count = {len(self.umeshes)}"
