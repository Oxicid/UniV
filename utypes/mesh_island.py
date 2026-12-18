# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


import typing  # noqa: F401 # pylint:disable=unused-import

from . import island
from . import umesh as _umesh  # noqa: F401 # pylint:disable=unused-import
from .umesh import UMesh
from bmesh.types import *


class MeshIsland:
    def __init__(self, faces: list[BMFace], umesh: UMesh):
        self.faces: list[BMFace] = faces
        self.umesh: UMesh = umesh
        self.value: float | int = -1  # value for different purposes

    def __select_force(self, state):
        for face in self.faces:
            face.select = state
            for e in face.edges:
                e.select = state
            for v in face.verts:
                v.select = state

    def _select_ex(self, state, mode):
        if mode == "FACE":
            for face in self.faces:
                face.select = state
        elif mode == "VERT":
            for face in self.faces:
                for v in face.verts:
                    v.select = state
        else:
            for face in self.faces:
                for e in face.edges:
                    e.select = state

    @property
    def select(self):
        raise NotImplementedError()

    @select.setter
    def select(self, state: bool):
        for face in self.faces:
            face.select = state

    def is_full_face_selected(self):
        return all(f.select for f in self)

    def is_full_face_deselected(self):
        return not any(f.select for f in self)

    @property
    def has_all_face_select(self):
        return all(f.select for f in self)

    @property
    def has_any_elem_select(self):
        if self.umesh.elem_mode == "FACE":
            return any(f.select for f in self)
        else:
            return any(v.select for f in self for v in f.verts)

    def to_adv_island(self) -> island.AdvIsland:
        adv_isl = island.AdvIsland(self.faces, self.umesh)
        adv_isl.value = self.value
        return adv_isl

    def calc_adv_subislands(self):
        assert self.faces
        assert self.umesh.uv
        all_added = set()
        adv_islands: list[island.AdvIsland] = []
        from .. import utils
        is_boundary = utils.is_boundary_func(self.umesh)

        for first_face in self.faces:
            if first_face in all_added:
                continue
            all_added.add(first_face)

            adv_island: list[BMFace] = [first_face]

            parts_of_island: list[BMFace] = [first_face]
            while parts_of_island:
                stack: list[BMFace] = []
                for f in parts_of_island:
                    for crn in f.loops:
                        pair_crn = crn.link_loop_radial_prev
                        ff = pair_crn.face
                        if ff in all_added or is_boundary(crn):
                            continue
                        all_added.add(ff)
                        stack.append(ff)

                adv_island.extend(stack)
                parts_of_island = stack

            adv_islands.append(island.AdvIsland(adv_island, self.umesh))

        assert len(self.faces) == sum(len(isl) for isl in adv_islands)
        return island.Islands(adv_islands, self.umesh)

    def calc_selected_edge_corners_iter(self):
        return (crn for f in self for crn in f.loops if crn.edge.select)

    def corners_iter(self):
        return (crn for f in self.faces for crn in f.loops)

    def __iter__(self):
        return iter(self.faces)

    def __getitem__(self, idx) -> BMFace:
        return self.faces[idx]

    def __len__(self):
        return len(self.faces)

    def __str__(self):
        return f"Faces count = {len(self.faces)}"


class MeshIslandsBase:

    @classmethod
    def calc_iter_ex(cls, umesh: UMesh, with_seams=True):
        isl: list[BMFace] = []

        for face in umesh.bm.faces:
            if not face.tag:
                continue
            face.tag = False

            stack = [face]
            temp = []

            while stack:
                for f in stack:
                    for crn in f.loops:
                        shared_crn = crn.link_loop_radial_prev
                        ff = shared_crn.face
                        # Skip appended or hidden/unselected.
                        if not ff.tag:
                            continue
                        # Skip if seamed.
                        if with_seams and crn.edge.seam:
                            continue
                        # Skip flipped.
                        if shared_crn.vert == crn.vert:
                            continue

                        temp.append(ff)
                        ff.tag = False

                isl.extend(stack)
                stack = temp
                temp = []

            yield isl
            isl = []

    @classmethod
    def calc_by_material_non_manifold_iter_ex(cls, umesh: UMesh):
        mesh_island: "list[BMFace]" = []

        for face in umesh.bm.faces:
            if not face.tag:
                continue
            face.tag = False

            stack = [face]
            temp = []

            while stack:
                for f in stack:
                    mtl_idx = f.material_index
                    for crn in f.loops:
                        link_face = crn.link_loop_radial_next.face
                        if link_face.tag and mtl_idx == link_face.material_index:
                            temp.append(link_face)
                            link_face.tag = False

                mesh_island.extend(stack)
                stack = temp
                temp = []

            yield mesh_island
            mesh_island = []

    @classmethod
    def calc_by_sharps_non_manifold_iter_ex(cls, umesh: UMesh):
        mesh_island: "list[BMFace]" = []

        for face in umesh.bm.faces:
            if not face.tag:
                continue
            face.tag = False

            stack = [face]
            temp = []

            while stack:
                for f in stack:
                    for crn in f.loops:
                        link_face = crn.link_loop_radial_next.face
                        if link_face.tag and crn.edge.smooth:
                            temp.append(link_face)
                            link_face.tag = False

                mesh_island.extend(stack)
                stack = temp
                temp = []

            yield mesh_island
            mesh_island = []

    @classmethod
    def calc_non_manifold_iter_ex(cls, umesh: UMesh, with_seams=True):
        isl: list[BMFace] = []
        for face in umesh.bm.faces:
            if not face.tag:
                continue
            face.tag = False

            stack = [face]
            temp = []

            while stack:
                for f in stack:
                    # Running through all the neighboring faces.
                    for crn in f.loops:
                        shared_crn = crn.link_loop_radial_prev
                        ff = shared_crn.face
                        # Skip appended and hidden/unselected faces.
                        if not ff.tag:
                            continue
                        # Skip if seamed.
                        if with_seams and crn.edge.seam:
                            continue

                        temp.append(ff)
                        ff.tag = False

                isl.extend(stack)
                stack = temp
                temp = []

            yield isl
            isl = []


class MeshIslands(MeshIslandsBase):
    def __init__(self, islands, umesh: UMesh):
        self.mesh_islands: list[MeshIsland] = islands
        self.umesh: UMesh = umesh
        self.value: float | int = -1  # value for different purposes
        self.sequence = []

    @classmethod
    def calc_selected(cls, umesh: UMesh, *, with_seams=True) -> "MeshIslands":
        if umesh.is_full_face_deselected:
            return cls([], umesh)
        umesh.tag_by_selected_faces()
        return cls([MeshIsland(i, umesh) for i in cls.calc_iter_ex(umesh, with_seams)], umesh)

    @classmethod
    def calc_extended(cls, umesh: _umesh.UMesh, *, with_seams=True) -> "MeshIslands":
        assert umesh.sync and not umesh.sync_valid
        umesh.tag_by_visible_faces()

        if umesh.is_full_face_selected:
            islands = [MeshIsland(i, umesh) for i in cls.calc_iter_ex(umesh, with_seams)]
        else:
            islands = []
            for faces in cls.calc_iter_ex(umesh, with_seams):
                isl = island.AdvIsland(faces, umesh)
                if not isl.is_full_face_deselected():
                    islands.append(MeshIsland(faces, umesh))
        return cls(islands, umesh)

    @classmethod
    def calc_extended_by_context(cls, umesh: _umesh.UMesh, *, with_seams=True) -> "MeshIslands":
        """Get islands with vertex select."""

        if umesh.elem_mode == "FACE":
            if umesh.is_full_face_deselected:
                return cls([], umesh)
        elif umesh.elem_mode == "VERT":
            if umesh.is_full_vert_deselected:
                return cls([], umesh)
        else:
            if umesh.is_full_edge_deselected:
                return cls([], umesh)

        assert umesh.sync and not umesh.sync_valid
        umesh.tag_by_visible_faces()

        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            islands = [MeshIsland(i, umesh) for i in cls.calc_iter_ex(umesh, with_seams)]
        else:
            islands = []
            for faces in cls.calc_iter_ex(umesh, with_seams):
                isl = island.AdvIsland(faces, umesh)
                if not isl.is_full_deselected_by_context():
                    islands.append(MeshIsland(faces, umesh))
        return cls(islands, umesh)

    @classmethod
    def calc_extended_any_edge(cls, umesh: _umesh.UMesh, *, with_seams=True) -> "MeshIslands":
        """Calc any edges selected islands"""
        assert umesh.sync
        if umesh.elem_mode == "FACE":
            if umesh.is_full_face_deselected:
                return cls([], umesh)
        else:
            if umesh.is_full_edge_deselected:
                return cls([], umesh)

        assert umesh.sync and not umesh.sync_valid
        umesh.tag_by_visible_faces()

        if umesh.is_full_face_selected:
            islands = [MeshIsland(i, umesh) for i in cls.calc_iter_ex(umesh, with_seams)]
        else:
            islands = []
            for faces in cls.calc_iter_ex(umesh, with_seams):
                if not island.AdvIsland(faces, umesh).is_full_edge_deselected():
                    islands.append(MeshIsland(faces, umesh))
        return cls(islands, umesh)

    @classmethod
    def calc_partial_selected(cls, umesh: _umesh.UMesh, *, with_seams=True) -> "MeshIslands":
        assert umesh.sync and not umesh.sync_valid
        if umesh.is_full_face_deselected:
            return cls([], umesh)
        if umesh.sync:
            if umesh.is_full_face_selected:
                return cls([], umesh)

        umesh.tag_by_visible_faces()

        islands = []
        for faces in cls.calc_iter_ex(umesh, with_seams):
            if island.AdvIsland(faces, umesh).is_partial_face_selected():
                islands.append(MeshIsland(faces, umesh))
        return cls(islands, umesh)

    @classmethod
    def calc_visible(cls, umesh: _umesh.UMesh, *, with_seams=True) -> "MeshIslands":
        umesh.tag_by_visible_faces()
        islands = [MeshIsland(i, umesh) for i in cls.calc_iter_ex(umesh, with_seams)]
        return cls(islands, umesh)

    @classmethod
    def calc_non_selected(cls, umesh: _umesh.UMesh, *, with_seams=True) -> "MeshIslands":
        """NOTE: Used in Stack"""
        if umesh.sync and umesh.is_full_face_selected:
            return cls([], umesh)

        umesh.tag_non_selected_faces()
        islands = [MeshIsland(i, umesh) for i in cls.calc_iter_ex(umesh, with_seams)]
        return cls(islands, umesh)

    @classmethod
    def calc_with_hidden(cls, umesh: _umesh.UMesh, *, with_seams=True) -> "MeshIslands":
        umesh.tag_all_faces(state=True)
        islands = [MeshIsland(i, umesh) for i in cls.calc_iter_ex(umesh, with_seams)]
        return cls(islands, umesh)

    def indexing(self):
        if sum(len(isl) for isl in self.mesh_islands) != len(self.umesh.bm.faces):
            for f in self.umesh.bm.faces:
                f.index = -1
        for idx, mesh_island in enumerate(self.mesh_islands):
            for face in mesh_island:
                face.index = idx

    def to_adv_islands(self) -> island.Islands:
        adv_islands = []
        for mesh_isl in self:
            adv_isl = island.AdvIsland(mesh_isl.faces, self.umesh)
            adv_isl.value = mesh_isl.value
            adv_islands.append(adv_isl)
        adv_islands_t = island.Islands(adv_islands, self.umesh)
        adv_islands_t.value = self.value
        return adv_islands_t

    def __iter__(self) -> typing.Iterator[MeshIsland]:
        return iter(self.mesh_islands)

    def __getitem__(self, idx) -> MeshIsland:
        return self.mesh_islands[idx]

    def __bool__(self):
        return bool(self.mesh_islands)

    def __len__(self):
        return len(self.mesh_islands)

    def __str__(self):
        return f"Mesh Islands count = {len(self.mesh_islands)}"
