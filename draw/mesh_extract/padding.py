# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import math
import bmesh
import itertools

from math import isclose
from mathutils import Vector
from mathutils.geometry import intersect_line_line_2d

from ... import utils
from ... import utypes
from ...utypes import UMesh
from ...utils import polyfill_beautify_2d, splitshift, splitshift_fast

def polyfill_add_to_buffer_2d(points, tris):
    for a, b, c in polyfill_beautify_2d(points):
        tris.append(points[a])
        tris.append(points[b])
        tris.append(points[c])


class AdvLine:
    def __init__(self, a: Vector, b: Vector, idx: int):
        self.next = self
        self.prev = self

        self.a = a
        self.b = b

        self.vec = (b - a).normalized()

        self.idx = idx
        self.flag = 0
        self.is_reducible_angle: bool = False

    def angle(self, other, fallback: float) -> float:
        return self.vec.angle(other.vec, fallback)

    def angle_signed(self, other, fallback: float) -> float:
        return self.vec.angle_signed(other.vec, fallback)

    def update_vec(self):
        v = self.vec
        v[:] = self.b
        v -= self.a
        v.normalize()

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

    def update_reducible_angle_status(self):
        if self is self.next:
            self.is_reducible_angle = False
            return

        self.calc_reducible_angle()
        self.next.calc_reducible_angle()
        self.prev.calc_reducible_angle()

    def calc_reducible_angle(self):
        self.is_reducible_angle = self.vec.angle_signed(self.next.vec, 0.0) > 0.0

    def isect_with_prolongation(self, other, offset: float, multiplayer: float=2.0):
        offset *= multiplayer
        return intersect_line_line_2d(self.a, self.b + (self.vec * offset), other.a - (other.vec * offset), other.b)

    def isect_with_first_prolongation(self, other, offset: float, multiplayer: float=2.0):
        return intersect_line_line_2d(self.a, self.b + (self.vec * (offset * multiplayer)), other.a, other.b)

    def isect_with_second_prolongation(self, other, offset: float, multiplayer: float=2.0):
        offset *= multiplayer
        return intersect_line_line_2d(self.a, self.b, other.a - (other.vec * offset), other.b)

    def isect(self, other):
        return intersect_line_line_2d(self.a, self.b, other.a, other.b)

    def collapse_to_next(self):
        nxt = self.next
        assert self is not nxt
        self.b = nxt.b

        self.next = nxt.next
        self.next.prev = self

        self.update_vec()
        self.update_reducible_angle_status()

        # Helping GC?
        nxt.next = None
        nxt.prev = None

    def collapse_to_next_simple(self):
        """ Only reassign pointers. """
        nxt = self.next
        self.next = nxt.next
        self.next.prev = self
        nxt.next = None
        nxt.prev = None

    def collapse_to_prev(self):
        prev = self.prev
        assert self is not prev
        self.a = prev.a

        self.prev = prev.prev
        self.prev.next = self

        self.update_vec()
        self.update_reducible_angle_status()

        # Helping GC?
        prev.next = None
        prev.prev = None

    def collapse_to_next_with_bna(self, co: Vector):
        tmp_nxt = self.next
        assert self is not tmp_nxt

        nxt = tmp_nxt.next
        tmp_nxt.next = None
        tmp_nxt.prev = None

        self.b = co.copy()
        self.next = nxt
        self.update_vec()

        nxt.a = co.copy()
        nxt.prev = self
        nxt.update_vec()

        self.update_reducible_angle_status()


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
        # assert self.next
        # assert self.prev

    def reduce_by_angle_until_break(self, abs_tol: float):
        vec = self.vec
        while True:
            if isclose(vec.angle(self.next.vec, 0.0), 0.0, abs_tol=abs_tol):
                if self is self.next:
                    return
                self.collapse_to_next()
            else:
                break

        while True:
            if isclose(vec.angle(self.prev.vec, 0.0), 0.0, abs_tol=abs_tol):
                if self is self.prev:
                    return
                self.collapse_to_prev()
            else:
                return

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


class Padding2D:

    @classmethod
    def extract_data(cls, umesh: UMesh, padding, abs_tol = 0.01):
        aspect = umesh.aspect
        if aspect > 1.0:
            padding *= aspect

        tris = []
        lines_ = []
        local_offset = -padding
        for seg in utypes.Segments.from_all_border_corners_fast_iter(umesh):
            # NOTE: That remove co-planars, usefully for isect.
            ret = cls.get_initialized_lines_from_reduced_segment_by_angle(seg, umesh, abs_tol)
            line, is_outer, is_flipped, seg_signed_area_uv, points = ret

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

            if not isclose(seg_signed_area_uv, 0, abs_tol=0.00001):
                line = cls.reduce(line, padding, abs_tol, is_outer, is_flipped, 1.6)

            # Filled case.
            if not is_outer:
                # After the reduce operation, there may be 4 (or possibly more) lines
                # left that have not been reduced because the sign has changed.

                if line.size_less_then(3):
                    polyfill_add_to_buffer_2d(points, tris)
                    continue

                if all(not l.is_reducible_angle for l in line.lines_iter()):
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

            if aspect != 1.0:
                aspect_mul = Vector((1.0 / aspect, 1.0))
                for l in line.lines_iter():
                    l.a *= aspect_mul
                    l.b *= aspect_mul

            cls.fill_lines_and_tris_from_segment(line, points, lines_, tris)

        return tris, lines_

    @staticmethod
    def get_initialized_lines_from_reduced_segment_by_angle(
                s: list[bmesh.types.BMLoop], umesh: utypes.UMesh, angle_tol: float) -> tuple[AdvLine | None, bool, bool, float, list[Vector]]:


        it = iter(s)
        uv = umesh.uv
        appended_without_check_crn_diff: Vector | None = None
        seg_signed_uv_area = 0.0
        face_signed_uv_area = 0.0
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
                    seg_signed_uv_area += b.cross(a)  # noqa
                    circular_points.append(a)

                appended_without_check_crn_diff = None
            else:
                a = crn[uv].uv
                b = crn.link_loop_next[uv].uv
                curr_diff = b - a
                circular_points.append(a)

                # Computing UV face areas is too expensive for this purpose, so the area is estimated using a single triangle.
                # Also, the area is not calculated for every single iteration.
                # NOTE: Calculating the area using `a`, `b`, and `c` in other places leads to an incorrect result due to gaps.
                c = crn.link_loop_next.link_loop_next[uv].uv
                face_signed_uv_area += a.cross(b) + b.cross(c) + c.cross(a)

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
                    seg_signed_uv_area += a.cross(b)  # noqa

                    a = b
                    appended_without_check_crn_diff = next_diff
                    break

        face_signed_uv_area *= 0.5

        size = len(circular_points)
        if size >= 3:
            # Keep crn with a length of zero or delete the flat one.
            seg_signed_uv_area += circular_points[-1].cross(circular_points[0])
            first_diff = circular_points[0] - circular_points[1]
            last_diff = circular_points[-1] - circular_points[0]
            if isclose(first_diff.angle(last_diff, 0.0), 0.0, abs_tol=angle_tol):
                if not isclose(first_diff.length, 0.0, abs_tol=0.00001):
                    circular_points[0] = circular_points.pop()
                    if size == 3:
                        return None, True, False, 0.0, circular_points
        else:
            if size == 1:
                circular_points.append(crn.link_loop_next[uv].uv)  # noqa
                if utils.all_equal(circular_points):
                    return None, True, False, 0.0, circular_points
                # For outering, for avoid `polyfill_beautify` (incorrect size).
                face_signed_uv_area = 1.0
                seg_signed_uv_area = 1.0

            elif size == 2:
                circular_points.append(crn_next.link_loop_next[uv].uv)  # noqa
                if utils.all_equal(circular_points) or (circular_points[1] == circular_points[2]):
                    return None, True, False, 0.0, circular_points
                face_signed_uv_area = 1.0
                seg_signed_uv_area = 0
            else:
                return None, True, False, 0.0, circular_points

        # Init lines.
        island_is_flipped = face_signed_uv_area < 0.0
        is_outer = (seg_signed_uv_area < 0.0) == island_is_flipped

        if not is_outer:
            if isclose(seg_signed_uv_area, 0, abs_tol=0.00001):
                is_outer = True
                island_is_flipped = True

        if island_is_flipped:
            # Normalize direction.
            seg_signed_uv_area = -seg_signed_uv_area
            circular_points.reverse()

        if umesh.aspect != 1.0:
            aspect_mul = Vector((umesh.aspect, 1.0))
            adv_lines = (AdvLine(a*aspect_mul, b*aspect_mul, i) for i, (a, b) in enumerate(splitshift_fast(circular_points)))
        else:
            adv_lines = (AdvLine(a.copy(), b.copy(), i) for i, (a, b) in enumerate(splitshift_fast(circular_points)))

        next_line: AdvLine | None = None
        for prev_line, next_line in splitshift(adv_lines):
            prev_line.next = next_line
            next_line.prev = prev_line
            prev_line.calc_reducible_angle()

        return next_line, is_outer, island_is_flipped, seg_signed_uv_area, circular_points

    @classmethod
    def reduce(cls, line: AdvLine, offset: float, abs_tol: float, is_outer: bool, is_flipped: bool, offs_mult: float) -> AdvLine:
        if not is_outer:
            offset *= offs_mult

        line = cls.reduce_by_two_length(line, offset, abs_tol)
        line = cls.reduce_small_sharp_edges_by_two_step(line, offset, is_flipped, abs_tol)
        line = cls.reduce_by_length(line, offset*0.8, abs_tol)
        line = cls.reduce_by_endpoints_distance(line, offset, abs_tol)
        return line


    @classmethod
    def reduce_small_sharp_edges_by_two_step(cls, first: AdvLine, offset: float, is_flipped: bool, abs_tol: float):
        while True:
            is_collapsed = False

            for l1 in first.lines_iter():
                if l1.is_reducible_angle:
                    continue

                l2 = l1.next
                if l2.is_reducible_angle:
                    l3 = l2.next
                    # TODO: Add right side case.
                    # TODO: Add isect without rotation.
                    if l1.point_is_left(l3.b) ^ is_flipped:
                        # Rotate `l3` like `l2` pivot, and prolongated intersect with `l1`, if `l3.b` on left.
                        #
                        #  *
                        #   \
                        #     \    l3
                        #       \
                        #         \
                        #           * <- pivot
                        #              \
                        #                 \
                        #            l2     *
                        #                   |
                        #                   |
                        #                   |  l1
                        #                   |
                        #                   |

                        tmp_l3 = AdvLine(l3.a.copy(), l3.b.copy(), 0)

                        angle = l2.angle_signed(tmp_l3, 0.0)
                        utils.rotate_2d([tmp_l3.b], -angle, tmp_l3.a)  # Rotate `l3` like `l2`.
                        tmp_l3.update_vec()

                        isect = l1.isect_with_prolongation(tmp_l3, offset, 2.0)
                        if isect:
                            if l1 is l3:
                                return l1

                            l1.collapse_to_next_with_bna(isect)
                            l1.reduce_by_angle_until_break(abs_tol)

                            first = l1
                            is_collapsed = True
                            break

                        # Intersect with `l1` with `l4`.
                        #
                        #              l4
                        #  * ------------------------
                        #    \  l3   *
                        #      \     ^
                        #        *
                        #          \   l2
                        #            *
                        #            |
                        #            |
                        #            |  l1
                        #            |
                        #            |

                        l4 = l3.next
                        isect = l1.isect_with_first_prolongation(l4, offset, 2.0)
                        if isect:
                            if (l1 is l3) or (l1 is l4):
                                return l1

                            l1.collapse_to_next_simple()
                            l1.collapse_to_next_with_bna(isect)

                            first = l1
                            is_collapsed = True
                            break

                    else:

                        # Intersect with `l1` with `l3`.
                        #
                        #              l3
                        #   * --------------------* l3.b
                        #    \       *
                        #      \     ^
                        #        \
                        #          \   l2
                        #            *
                        #            |
                        #            |
                        #            |  l1
                        #            |
                        #            |

                        isect = l1.isect_with_first_prolongation(l3, offset, 2.0)
                        if isect:
                            if l1 is l3:
                                return l1

                            l1.collapse_to_next_with_bna(isect)

                            first = l1
                            is_collapsed = True
                            break

                        # Intersect `l1` to `l4`.
                        #
                        #        * --------------------*
                        #      /     *   l4
                        #    /  l3   ^
                        #   *
                        #    \
                        #      \
                        #        \   l2
                        #          \
                        #           *
                        #           |
                        #           |
                        #           |  l1
                        #           |
                        #           |

                        l4 = l3.next
                        isect = l1.isect_with_first_prolongation(l4, offset, 1.5)
                        if isect:
                            if (l1 is l3) or (l1 is l4) :
                                return l1

                            l1.collapse_to_next_simple()
                            l1.collapse_to_next_with_bna(isect)
                            first = l1
                            is_collapsed = True
                            break

                        # Intersect `l4` to `l2`.
                        #
                        #   |
                        #   |  l1
                        #   |
                        #   *
                        #    \     l2
                        #      \
                        #     *  \
                        #     ^    *
                        #        /
                        #      /   l3
                        #     *
                        #     |
                        #     |  l4
                        #     |
                        #

                        if not l3.is_reducible_angle:
                            isect = l2.isect_with_second_prolongation(l4, offset, 2.0)
                            if isect:
                                if (l1 is l3) or (l1 is l4):
                                    return l1

                                l2.collapse_to_next_with_bna(isect)
                                first = l1
                                is_collapsed = True
                                break

            if not is_collapsed:
                return first

    @classmethod
    def reduce_by_two_length(cls, first: AdvLine, offset: float, abs_tol: float):
        if first is first.next:
            return first

        while True:
            is_collapsed = False

            for l1 in first.lines_iter():
                if l1.is_reducible_angle:
                    if l1.length <= offset:
                        l2 = l1.next
                        if l2.length <= offset:

                            l3 = l2.next
                            if l3.is_reducible_angle and l3.length <= offset:
                                mid_value = l3.a.lerp(l3.b, 0.5)
                                l1.collapse_to_next_with_bna(mid_value)
                            else:
                                l1.collapse_to_next()
                            l1.reduce_by_angle_until_break(abs_tol)

                            if l1 is l1.next:
                                return l1

                            first = l1.next
                            is_collapsed = True
                            break

            if not is_collapsed:
                return first

    @classmethod
    def reduce_by_length(cls, first: AdvLine, offset: float, abs_tol: float):
        # Collapse by single length.
        if first is first.next:
            return first

        while True:
            is_collapsed = False

            for l1 in first.lines_iter():
                # TODO: Reduce length like in two endpoints, with intersects.
                if l1.is_reducible_angle:  # TODO: Add prolongate isect, if `l2.is_reducible_angle` and not `is_outer`
                    l2 = l1.next
                    if l2.length <= offset:
                        # If collapse edges is simply applied here, it may collapse multiple times and create an unattractive bevel on the inner segments.
                        #  If subsequent edges are subject to this kind of collapse, first try to reduce them.
                        #
                        #                   *
                        #                 /    l4
                        #               *
                        #      l2    /    l3
                        #      _  *
                        #   *
                        #   |
                        #   |
                        #   | l1
                        #   |
                        #   |

                        l3 = l2.next
                        if l1.length > offset and (l1 is not l3):
                            if l3.length <= offset:
                                l4 = l3.next
                                if (l4.length <= offset) and (l4 is not l1):
                                    isect = l2.isect_with_prolongation(l4, offset, 2.0)

                                    # Collapse with isect or simple collapse.
                                    if isect:
                                        l2.collapse_to_next_with_bna(isect)
                                    else:
                                        l2.collapse_to_next()
                                        l1.reduce_by_angle_until_break(abs_tol)
                                else:
                                    # Simple collapse.
                                    l2.collapse_to_next()
                                    l1.reduce_by_angle_until_break(abs_tol)

                                first = l1
                                is_collapsed = True
                                break
                            # If `l3` is long, then collapse by angle
                            elif not l2.is_reducible_angle:
                                angle = l2.angle(l3, 0.0)
                                if angle <= math.radians(20):

                                    isect = l1.isect_with_prolongation(l3, offset)
                                    if isect:
                                        l1.collapse_to_next_with_bna(isect)

                                        first = l1
                                        is_collapsed = True
                                        break
                                    elif angle <= math.radians(5):
                                        l1.collapse_to_next()
                                        l1.reduce_by_angle_until_break(abs_tol)

                                        first = l1
                                        is_collapsed = True
                                        break

                        if l1 is l2:
                            return l1

                        l1.collapse_to_next()
                        l1.reduce_by_angle_until_break(abs_tol)

                        if l1 is l2.next:
                            return l1

                        first = l1.next
                        is_collapsed = True
                        break

            if not is_collapsed:
                return first


    @classmethod
    def reduce_by_endpoints_distance(cls, first: AdvLine, offset: float, abs_tol: float):
        while True:
            is_collapsed = False

            for l1 in first.lines_iter():
                l2 = l1.next  # noqa
                if l2.is_reducible_angle:
                    l3 = l2.next
                    if (l2.a - l3.b).length <= offset:
                        if l2 is l3:
                            return first

                        # A simple collapse can significantly alter the topology.
                        # First, check for intersections with the next two edges to achieve more stable results.
                        if not l1.is_reducible_angle and (l1 is not l3):
                            # Isect with `l3`.
                            #   *
                            #   |\
                            #   | \*<     *---------------------  <= l1
                            #   |  \     /
                            #   | l3\   / l2
                            #   |    \ /
                            #   |     *
                            #   |
                            #   | l4
                            #   |

                            isect = l1.isect_with_first_prolongation(l3, offset)
                            if isect:
                                l1.collapse_to_next_with_bna(isect)
                                l1.reduce_by_angle_until_break(abs_tol)

                                # Collapse new, small reducible `l2` by length.
                                first = l1.next
                                if first.is_reducible_angle and (first.length <= offset):
                                    if first is not first.next:
                                        first.collapse_to_next()
                                is_collapsed = True
                                break

                            # Isect with l4. Remove two edges.
                            #   |
                            #   | l4
                            #   |
                            #   | *<            *---------------------  <= l1
                            #   |              /
                            #   *            /
                            #    \         /
                            #   l3 \     / l2
                            #        \ /
                            #         *
                            #

                            l4 = l3.next
                            isect = l1.isect_with_first_prolongation(l4, offset)
                            if isect and (l1 is not l4):
                                l1.collapse_to_next_simple()
                                l1.collapse_to_next_with_bna(isect)

                                # Collapse small length.
                                first = l1.next
                                if first.is_reducible_angle and (first.length <= offset):
                                    if first is not first.next:
                                        first.collapse_to_next()
                                        first.reduce_by_angle_until_break(abs_tol)
                                is_collapsed = True

                                break

                        l2.collapse_to_next()
                        l2.reduce_by_angle_until_break(abs_tol)

                        first = l2
                        is_collapsed = True
                        break

            if not is_collapsed:
                return first

    @classmethod
    def final_clip_from_offset_lines(cls, lead_line: AdvLine, offset: float, is_outer: bool, seg_signed_area_uv: float):
        has_potential_self_isect = False
        for line in lead_line.lines_iter():
            isect = line.isect_with_prolongation(line.next, offset)
            if isect:
                line.bna = isect
            elif not has_potential_self_isect:
                if line.is_reducible_angle:
                    has_potential_self_isect = True

        if not has_potential_self_isect or isclose(seg_signed_area_uv, 0, abs_tol=0.00001):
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
                                first_line.collapse_to_next_simple()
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
    def fill_lines_and_tris_from_segment(line: AdvLine, points: list[Vector], lines_: list[Vector], tris: list[Vector]):

        lines_append = lines_.append
        tris_append = tris.append
        for l in line.lines_iter():
            a = l.a
            b = l.b
            lines_append(a)
            lines_append(b)

            # Non-linked case.
            c = l.next.a
            if b != c:

                lines_append(b)
                lines_append(c)

                tris_append(b)
                tris_append(points[l.next.idx])
                tris_append(c)

            if l.idx + 1 == l.next.idx:
                # Add quad.
                c = points[l.idx]
                d = points[l.next.idx]

                tris_append(c)
                tris_append(b)
                tris_append(a)

                tris_append(c)
                tris_append(d)
                tris_append(b)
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

                    tris_append(c)
                    tris_append(b)
                    tris_append(a)

                    tris_append(c)
                    tris_append(d)
                    tris_append(b)
                else:
                    points_slice = [a] + points[l.idx:] + points[:l.next.idx + 1] + [b]
                    polyfill_add_to_buffer_2d(points_slice, tris)
