# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


import bmesh

from bmesh.types import BMFace, BMLoop, BMLayerItem
from math import isclose
from mathutils import Vector
from mathutils.geometry import area_tri, intersect_point_tri_2d


def poly_to_tri_count(poly_count: int, corner_count: int) -> int:
    assert (not poly_count or corner_count > poly_count * 2)
    return corner_count - (poly_count * 2)


def face_centroid_uv(f: BMFace, uv: BMLayerItem):
    value = Vector((0, 0))
    loops = f.loops
    for l in loops:
        value += l[uv].uv
    return value / len(loops)


def calc_face_area_3d(f, scale) -> float:
    """newell cross"""
    n = Vector()
    corners = f.loops
    v_prev = corners[-1].vert.co * scale
    for crn in corners:
        v_curr = crn.vert.co * scale
        # inplace optimization ~20%: n += (v_prev.yzx - v_curr.yzx) * (v_prev.zxy + v_curr.zxy)
        v_prev_yzx = v_prev.yzx
        v_prev_zxy = v_prev.zxy

        v_prev_yzx -= v_curr.yzx
        v_prev_zxy += v_curr.zxy

        v_prev_yzx *= v_prev_zxy
        n += v_prev_yzx

        v_prev = v_curr
    return n.length * 0.5

def calc_face_area_from_coords_3d_squared(coords) -> float:
    """newell cross"""
    n = Vector()
    co_prev = coords[-1]
    for co_curr in coords:
        # inplace optimization ~20%: n += (co_prev.yzx - co_curr.yzx) * (co_prev.zxy + co_curr.zxy)
        co_prev_yzx = co_prev.yzx
        co_prev_zxy = co_prev.zxy

        co_prev_yzx -= co_curr.yzx
        co_prev_zxy += co_curr.zxy

        co_prev_yzx *= co_prev_zxy
        n += co_prev_yzx

        co_prev = co_curr
    return n.length

def calc_faces_area_scaled_fn(scale):
    from . import vec_isclose, vec_isclose_to_uniform_abs
    def catcher(scale_xyz, scale_z):
        if vec_isclose_to_uniform_abs(scale_xyz):
            return BMFace.calc_area

        elif vec_isclose(scale_xyz, scale_xyz.xxx):
            def calc_area_z(f):
                return f.calc_area() * scale_z
            return calc_area_z
        else:
            def calc_area_xyz(f):
                return calc_face_area_3d(f, scale_xyz)
            return calc_area_xyz

    scale = Vector([abs(c) for c in scale])
    return catcher(scale, scale.z ** 2)


def calc_face_area_uv(f, uv) -> float:
    corners = f.loops
    n = len(corners) == 4
    if n:
        l1 = corners[0][uv].uv
        l2 = corners[1][uv].uv
        l3 = corners[2][uv].uv
        l4 = corners[3][uv].uv

        return area_tri(l1, l2, l3) + area_tri(l3, l4, l1)
    elif n == 3:
        crn_a, crn_b, crn_c = corners
        return area_tri(crn_a[uv].uv, crn_b[uv].uv, crn_c[uv].uv)
    else:
        area = 0.0
        first_crn_co = corners[-1][uv].uv
        for crn in corners:
            next_crn_co = crn[uv].uv
            area += first_crn_co.cross(next_crn_co)
            first_crn_co = next_crn_co
        return abs(area) * 0.5

def calc_vert_centroid_from_faces(faces: list[BMFace]):
    visited_verts = set()
    total = 0
    sum_pos = Vector()
    for f in faces:
        for v in f.verts:
            if v not in visited_verts:
                sum_pos += v.co
                total += 1
                visited_verts.add(v)
    return sum_pos / total

def calc_signed_area_uv_from_points_unnormalized(points) -> float:
    area = 0.0
    first_crn_co = points[-1]
    for next_crn_co in points:
        area += first_crn_co.cross(next_crn_co)
        first_crn_co = next_crn_co
    return area

def calc_signed_face_area_uv(f, uv) -> float:
    area = 0.0
    corners = f.loops
    prev_uv_co = corners[-1][uv].uv
    for crn in corners:
        next_uv_co = crn[uv].uv
        area += prev_uv_co.cross(next_uv_co)
        prev_uv_co = next_uv_co
    return area * 0.5


def calc_signed_face_area_uv_exact_unnormalized(f, uv) -> float:
    corners = f.loops

    n = len(corners)
    if n == 4:
        l0, l1, l2, l3 = f.loops

        a = l0[uv].uv
        b = l1[uv].uv
        c = l2[uv].uv
        d = l3[uv].uv

        return a.cross(b) + b.cross(c) + c.cross(d) + d.cross(a)

    elif n == 3:
        a = corners[0][uv].uv
        b = corners[1][uv].uv
        c = corners[2][uv].uv

        ab = b - a
        ac = c - a

        return ab.cross(ac)
    else:

        bm = bmesh.new()
        bm.faces.new([bm.verts.new(crn[uv].uv.to_3d()) for crn in corners])
        bm.faces.ensure_lookup_table()
        bm.normal_update()

        res = bmesh.ops.triangulate(bm, faces=bm.faces)  # beauty by default

        total_area = 0.0
        for f in res["faces"]:
            verts = f.verts

            a = verts[0].co.xy
            b = verts[1].co.xy
            c = verts[2].co.xy

            ab = b - a
            ac = c - a

            total_area += ab.cross(ac)

        bm.free()
        return total_area


def calc_total_area_uv(faces, uv):
    return sum(calc_face_area_uv(f, uv) for f in faces)


def calc_total_area_3d(faces, scale=None):
    if scale:
        avg_scale = sum(abs(s_) for s_ in scale) / 3
        if all(isclose(abs(s_), avg_scale, abs_tol=0.01) for s_ in scale):
            return sum(f.calc_area() for f in faces) * avg_scale**2
        # newell_cross
        area = 0.0
        for f in faces:
            n = Vector()
            corners = f.loops
            v_prev = corners[-1].vert.co * scale
            for crn in corners:
                v_curr = crn.vert.co * scale
                # (inplace optimization ~20%) - n += (v_prev.yzx - v_curr.yzx) * (v_prev.zxy + v_curr.zxy)
                v_prev_yzx = v_prev.yzx
                v_prev_zxy = v_prev.zxy

                v_prev_yzx -= v_curr.yzx
                v_prev_zxy += v_curr.zxy

                v_prev_yzx *= v_prev_zxy
                n += v_prev_yzx

                v_prev = v_curr

            area += n.length
        return area * 0.5

    else:
        return sum(f.calc_area() for f in faces)


def calc_max_length_uv_crn_for_save_transform(corners, uv) -> BMLoop:
    max_length = -1.0
    max_crn = corners[-1]
    prev_co = max_crn[uv].uv
    for crn in corners:
        curr_co = crn[uv].uv
        new_length = (prev_co - curr_co).length_squared
        if new_length > max_length:
            max_crn = crn
            max_length = new_length
        prev_co = curr_co
    return max_crn.link_loop_prev


def calc_max_length_uv_crn_with_dist(corners, uv):
    max_length = -1.0
    v1 = Vector()
    v2 = Vector()

    for crn in corners:
        v1_ = crn[uv].uv
        v2_ = crn.link_loop_next[uv].uv
        new_length = (v1_ - v2_).length
        if new_length > max_length:
            v1 = v1_
            v2 = v2_
            max_length = new_length

    return max_length, v1.copy(), v2.copy()


def is_flipped_uv(f, uv) -> bool:
    crn_iter = crn_first = f.loops[0]

    cross: float = 0.0
    crn_uv = crn_iter[uv].uv
    while True:
        crn_iter = crn_iter.link_loop_next
        crn_uv_next = crn_iter[uv].uv
        cross += (crn_uv_next[0] - crn_uv[0]) * (crn_uv_next[1] + crn_uv[1])
        if crn_iter == crn_first:
            break
        crn_uv = crn_uv_next
    return cross > 0.0


def point_inside_face(pt, f, uv):
    corners = f.loops
    n = len(corners)
    if n == 4:
        p1 = corners[0][uv].uv
        p2 = corners[1][uv].uv
        p3 = corners[2][uv].uv
        p4 = corners[3][uv].uv
        return intersect_point_tri_2d(pt, p1, p2, p3) or intersect_point_tri_2d(pt, p3, p4, p1)
    elif n == 3:
        crn_a, crn_b, crn_c = corners
        return intersect_point_tri_2d(pt, crn_a[uv].uv, crn_b[uv].uv, crn_c[uv].uv)
    else:
        p1 = corners[0][uv].uv
        p2 = corners[1][uv].uv
        for i in range(2, len(corners)):
            p3 = corners[i][uv].uv
            if intersect_point_tri_2d(pt, p1, p2, p3):
                return True
            p2 = p3
        return False


def polyfill_beautify(coords) -> list[list[int]]:
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(co) for co in coords])
    bm.faces.ensure_lookup_table()
    bm.normal_update()  # TODO: Test uv_parametrization with zero normal (if bad set normal to 0, 0, 1)

    res = bmesh.ops.triangulate(bm, faces=bm.faces)  # Beauty by default.
    tris = [[v.index for v in f.verts] for f in res["faces"]]

    bm.free()
    return tris

def polyfill_beautify_2d(coords) -> list[list[int]]:
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(co.to_3d()) for co in coords])
    bm.faces.ensure_lookup_table()
    bm.normal_update()  # TODO: Test uv_parametrization with zero normal (if bad set normal to 0, 0, 1)

    res = bmesh.ops.triangulate(bm, faces=bm.faces)  # Beauty by default.
    tris = [[v.index for v in f.verts] for f in res["faces"]]

    bm.free()
    return tris


def BM_mesh_elem_index_ensure_loops(umesh):
    BM_LOOP = 4
    htype_needed = umesh.c_umesh.bm.contents.elem_index_dirty & BM_LOOP
    if htype_needed == 0:
        return

    corners = (crn for f in umesh.bm.faces for crn in f.loops)
    i = 0
    for i, crn in enumerate(corners):
        crn.index = i

    if umesh.c_umesh.bm.contents.totloop:
        assert i+1 == umesh.c_umesh.bm.contents.totloop

    umesh.c_umesh.bm.contents.elem_index_dirty &= ~BM_LOOP
