# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


import typing
import bmesh
import ctypes as ct

from bmesh.types import BMesh, BMFace, BMEdge, BMVert, BMLoop

from .. import utypes

USE_GENERIC_UV_SYNC = hasattr(BMesh, "uv_select_sync_valid")

def gen_to_list(lst):
    if isinstance(lst, typing.Generator):
        return list(lst)
    return lst


def calc_selected_uv_faces_iter(umesh: "utypes.UMesh") -> "typing.Generator[BMFace] | bmesh.types.BMFaceSeq | list":
    from .. import fastapi
    if fastapi.FastAPI.lib:

        bm_id = ct.addressof(umesh.c_bm_p.contents)
        assert ct.addressof(umesh.c_umesh.bm.contents) == bm_id
        py_faces_offset, incref_face = umesh.c_bm_p.contents.pdata.ensure_py_faces_and_get_offset(umesh)
        if py_faces_offset >= 0:
            faces = fastapi.FastAPI.lib.PyUtils_get_filtered_selected_uv_faces(ct.byref(umesh.c_umesh), py_faces_offset)
            _incref = incref_face.index
            assert bm_id == ct.addressof(umesh.c_bm_p.contents)
            return faces

    if umesh.is_full_face_deselected:
        return []

    if umesh.sync:
        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            return umesh.bm.faces

        if USE_GENERIC_UV_SYNC:
            if umesh.sync_valid:
                if umesh.is_full_face_selected:
                    return (f for f in umesh.bm.faces if f.uv_select)
                return (f for f in umesh.bm.faces if f.uv_select and not f.hide)
        return (f for f in umesh.bm.faces if f.select)
    else:
        from . import get_face_select_simple_func
        get_select_simple = get_face_select_simple_func(umesh)

        if umesh.is_full_face_selected:
            return (f for f in umesh.bm.faces if get_select_simple(f))
        else:
            return (f for f in umesh.bm.faces if get_select_simple(f) and f.select)

def calc_selected_uv_faces(umesh: "utypes.UMesh") -> list[BMFace]:
    return gen_to_list(calc_selected_uv_faces_iter(umesh))


def calc_selected_3d_verts_iter(umesh: "utypes.UMesh") -> typing.Iterable[BMVert]:
    if umesh.is_full_vert_deselected:
        return []
    if umesh.is_full_vert_selected:
        return umesh.bm.verts
    return (v for v in umesh.bm.verts if v.select)

def calc_selected_3d_verts(umesh: "utypes.UMesh") -> list[BMVert] | typing.Any:
    return gen_to_list(calc_selected_3d_verts_iter(umesh))


def calc_selected_3d_edges(umesh: "utypes.UMesh") -> list[BMEdge] | typing.Any:
    return gen_to_list(calc_selected_3d_edges_iter(umesh))

def calc_selected_3d_edges_iter(umesh: "utypes.UMesh") -> list[BMEdge] | typing.Any:
    if umesh.is_full_edge_selected:
        return umesh.bm.edges
    if umesh.is_full_edge_deselected:
        return []
    return (e for e in umesh.bm.edges if e.select)


def calc_visible_uv_faces_iter(umesh: "utypes.UMesh") -> typing.Iterable[BMFace]:
    if umesh.is_full_face_selected:
        return umesh.bm.faces

    from .. import fastapi
    if fastapi.FastAPI.lib:

        bm_id = ct.addressof(umesh.c_bm_p.contents)
        assert ct.addressof(umesh.c_umesh.bm.contents) == bm_id
        py_faces_offset, incref_face = umesh.c_bm_p.contents.pdata.ensure_py_faces_and_get_offset(umesh)
        if py_faces_offset >= 0:
            faces = fastapi.FastAPI.lib.PyUtils_get_filtered_visible_uv_faces(ct.byref(umesh.c_umesh), py_faces_offset)
            _incref = incref_face.index
            assert bm_id == ct.addressof(umesh.c_bm_p.contents)
            return faces

    if umesh.sync:
        return (f for f in umesh.bm.faces if not f.hide)
    else:
        if umesh.is_full_face_deselected:
            return []
        return (f for f in umesh.bm.faces if f.select)

def calc_visible_uv_faces(umesh) -> typing.Sequence[BMFace]:
    return gen_to_list(calc_visible_uv_faces_iter(umesh))


def calc_unselected_uv_faces_iter(umesh: "utypes.UMesh") -> typing.Iterable[BMFace]:
    from .. import fastapi
    if fastapi.FastAPI.lib:

        bm_id = ct.addressof(umesh.c_bm_p.contents)
        assert ct.addressof(umesh.c_umesh.bm.contents) == bm_id
        py_faces_offset, incref_face = umesh.c_bm_p.contents.pdata.ensure_py_faces_and_get_offset(umesh)
        if py_faces_offset >= 0:
            faces = fastapi.FastAPI.lib.PyUtils_get_filtered_unselected_uv_faces(ct.byref(umesh.c_umesh), py_faces_offset)
            _incref = incref_face.index
            assert bm_id == ct.addressof(umesh.c_bm_p.contents)
            return faces

    if umesh.sync:
        if umesh.is_full_face_selected_for_avoid_force_explicit_check:
            return []

        if umesh.sync_valid:
            if umesh.is_full_face_selected:
                return (f for f in umesh.bm.faces if not f.uv_select)
            return (f for f in umesh.bm.faces if not (f.uv_select or f.hide))
        else:
            return (f for f in umesh.bm.faces if not (f.select or f.hide))
    else:
        from . import get_face_select_simple_func
        get_face_select_simple = get_face_select_simple_func(umesh)

        if umesh.is_full_face_deselected:
            return []
        if umesh.is_full_face_selected:
            return (f for f in umesh.bm.faces if not get_face_select_simple(f))
        return (f for f in umesh.bm.faces if not get_face_select_simple(f) and f.select)

def calc_unselected_uv_faces(umesh: "utypes.UMesh") -> list[BMFace]:
    return gen_to_list(calc_unselected_uv_faces_iter(umesh))


def calc_uv_faces(umesh: "utypes.UMesh", *, selected) -> typing.Iterable[BMFace]:
    if selected:
        return calc_selected_uv_faces(umesh)
    return calc_visible_uv_faces(umesh)


def calc_selected_uv_vert_iter(umesh: "utypes.UMesh") -> "typing.Generator[BMLoop] | tuple":
    from .. import fastapi
    if fastapi.FastAPI.lib:

        bm_id = ct.addressof(umesh.c_bm_p.contents)
        assert ct.addressof(umesh.c_umesh.bm.contents) == bm_id
        py_corners_offset, incref_crn = umesh.c_bm_p.contents.ldata.ensure_py_corners_and_get_offset(umesh)
        if py_corners_offset >= 0:
            corners = fastapi.FastAPI.lib.PyUtils_get_filtered_selected_uv_vert(ct.byref(umesh.c_umesh), py_corners_offset)
            _incref = incref_crn.index
            assert bm_id == ct.addressof(umesh.c_bm_p.contents)
            return corners

    # TODO: Use yield from.
    if umesh.is_full_vert_deselected:
        return ()

    if umesh.sync:
        if umesh.sync_valid:
            if umesh.is_full_face_selected:
                return (crn for f in umesh.bm.faces for crn in f.loops if crn.uv_select_vert)
            return (crn for f in umesh.bm.faces if not f.hide for crn in f.loops if crn.uv_select_vert)
        else:
            if umesh.is_full_vert_selected:
                return (crn for f in umesh.bm.faces for crn in f.loops)
            return (crn for f in umesh.bm.faces if not f.hide for crn in f.loops if crn.vert.select)
    else:
        if umesh.is_full_face_deselected:
            return ()
        from . import get_vert_select_simple_func
        get_vert_select_simple = get_vert_select_simple_func(umesh)

        if umesh.is_full_face_selected:
            return (crn for f in umesh.bm.faces for crn in f.loops if get_vert_select_simple(crn))
        return (crn for f in umesh.bm.faces if f.select for crn in f.loops if get_vert_select_simple(crn))

def calc_selected_uv_vert(umesh: "utypes.UMesh") -> "list[BMLoop]":
    return gen_to_list(calc_selected_uv_vert_iter(umesh))


def calc_selected_uv_edge_iter(umesh: "utypes.UMesh") -> typing.Iterable[BMLoop]:
    from .. import fastapi
    if fastapi.FastAPI.lib:

        bm_id = ct.addressof(umesh.c_bm_p.contents)
        assert ct.addressof(umesh.c_umesh.bm.contents) == bm_id
        py_corners_offset, incref_crn = umesh.c_bm_p.contents.ldata.ensure_py_corners_and_get_offset(umesh)
        if py_corners_offset >= 0:
            corners = fastapi.FastAPI.lib.PyUtils_get_filtered_selected_uv_edge(ct.byref(umesh.c_umesh), py_corners_offset)
            _incref = incref_crn.index
            assert bm_id == ct.addressof(umesh.c_bm_p.contents)
            return corners

    if umesh.is_full_edge_deselected:
        return ()

    if umesh.sync:
        if umesh.sync_valid:
            if umesh.is_full_face_selected:
                return (crn for f in umesh.bm.faces for crn in f.loops if crn.uv_select_edge)
            return (crn for f in umesh.bm.faces if not f.hide for crn in f.loops if crn.uv_select_edge)
        else:
            if umesh.is_full_edge_selected:
                return (crn for f in umesh.bm.faces for crn in f.loops)
            return (crn for f in umesh.bm.faces if not f.hide for crn in f.loops if crn.edge.select)
    else:
        if umesh.is_full_face_deselected:
            return ()
        from . import get_edge_select_simple_func
        get_edge_select_simple = get_edge_select_simple_func(umesh)

        if umesh.is_full_face_selected:
            return (crn for f in umesh.bm.faces for crn in f.loops if get_edge_select_simple(crn))
        return (crn for f in umesh.bm.faces if f.select for crn in f.loops if get_edge_select_simple(crn))

def calc_selected_uv_edge(umesh: "utypes.UMesh") -> list[BMLoop]:
    return gen_to_list(calc_selected_uv_edge_iter(umesh))


def calc_selected_uv_edges_from_linked_selected_face(umesh: "utypes.UMesh") -> list[BMLoop]:
    """Similar to calc_selected_uv_edges, but for invalid sync mode it excludes edges that are not linked to selected faces."""
    if umesh.is_full_face_deselected:
        return []

    if umesh.sync:
        if umesh.sync_valid:
            if umesh.is_full_face_selected:
                return [crn for f in umesh.bm.faces for crn in f.loops if crn.uv_select_edge]
            return [crn for f in umesh.bm.faces if not f.hide for crn in f.loops if crn.uv_select_edge]
        else:
            if umesh.is_full_edge_selected:
                return [crn for f in umesh.bm.faces for crn in f.loops]

            # Select isolated
            from .bm_tag import is_boundary_func
            is_boundary = is_boundary_func(umesh)

            selected_corners = []
            for f in umesh.bm.faces:
                if f.select:
                    selected_corners.extend(f.loops)
                elif not f.hide:
                    for crn in f.loops:
                        if crn.link_loop_radial_prev.face.select:
                            if is_boundary(crn):
                                continue
                            selected_corners.append(crn)
            return selected_corners
    else:
        if umesh.is_full_face_deselected:
            return []

        from . import get_edge_select_simple_func
        get_edge_select_simple = get_edge_select_simple_func(umesh)

        if umesh.is_full_face_selected:
            return [crn for f in umesh.bm.faces for crn in f.loops if get_edge_select_simple(crn)]
        return [crn for f in umesh.bm.faces if f.select for crn in f.loops if get_edge_select_simple(crn)]

# TODO: add calc_unselected_uv_edges func
def calc_visible_uv_corners_iter(umesh: "utypes.UMesh") -> typing.Iterable[BMLoop]:
    from .. import fastapi
    if fastapi.FastAPI.lib:

        bm_id = ct.addressof(umesh.c_bm_p.contents)
        assert ct.addressof(umesh.c_umesh.bm.contents) == bm_id
        py_corners_offset, incref_crn = umesh.c_bm_p.contents.ldata.ensure_py_corners_and_get_offset(umesh)
        if py_corners_offset >= 0:
            corners = fastapi.FastAPI.lib.PyUtils_get_filtered_visible_uv_corners(ct.byref(umesh.c_umesh), py_corners_offset)
            _incref = incref_crn.index
            assert bm_id == ct.addressof(umesh.c_bm_p.contents)
            return corners

    if umesh.sync:
        if umesh.is_full_face_selected:
            return (crn for f in umesh.bm.faces for crn in f.loops)
        return (crn for f in umesh.bm.faces if not f.hide for crn in f.loops)

    if umesh.is_full_face_deselected:
        return []
    if umesh.is_full_face_selected:
        return (crn for f in umesh.bm.faces for crn in f.loops)
    return (crn for f in umesh.bm.faces if f.select for crn in f.loops)

def calc_visible_uv_corners(umesh: "utypes.UMesh") -> list[BMLoop]:
    return gen_to_list(calc_visible_uv_corners_iter(umesh))


def calc_uv_corners(umesh: "utypes.UMesh", *, selected) -> list[BMLoop]:
    if selected:
        return calc_selected_uv_vert(umesh)
    return calc_visible_uv_corners(umesh)
