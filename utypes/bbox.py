# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import math
import copy
import typing

from math import inf, floor
from mathutils import Vector, Matrix
from bmesh.types import BMLoop, BMLayerItem


class BBox:
    @classmethod
    def calc_bbox(cls, coords):
        xmin = math.inf
        xmax = -math.inf
        ymin = math.inf
        ymax = -math.inf

        for x, y in coords:
            if xmin > x:
                xmin = x
            if xmax < x:
                xmax = x
            if ymin > y:
                ymin = y
            if ymax < y:
                ymax = y
        return cls(xmin, xmax, ymin, ymax)

    @classmethod
    def calc_bbox_uv(cls, group, uv):
        xmin = math.inf
        xmax = -math.inf
        ymin = math.inf
        ymax = -math.inf

        for face in group:
            for loop in face.loops:
                x, y = loop[uv].uv
                if xmin > x:
                    xmin = x
                if xmax < x:
                    xmax = x
                if ymin > y:
                    ymin = y
                if ymax < y:
                    ymax = y

        return cls(xmin, xmax, ymin, ymax)

    @classmethod
    def calc_bbox_with_extrema_corners(
        cls, corners: "typing.Iterable[BMLoop]", uv: BMLayerItem
    ) -> "tuple[BBox, tuple[BMLoop, ...]]":
        xmin = math.inf
        xmax = -math.inf
        ymin = math.inf
        ymax = -math.inf
        xmin_crn = xmax_crn = ymin_crn = ymax_crn = None
        for crn in corners:
            x, y = crn[uv].uv
            if x < xmin:
                xmin = x
                xmin_crn = crn
            if x > xmax:
                xmax = x
                xmax_crn = crn
            if y < ymin:
                ymin = y
                ymin_crn = crn
            if y > ymax:
                ymax = y
                ymax_crn = crn

        assert isinstance(xmin_crn, BMLoop)
        assert isinstance(xmax_crn, BMLoop)
        assert isinstance(ymin_crn, BMLoop)
        assert isinstance(ymax_crn, BMLoop)

        return cls(xmin, xmax, ymin, ymax), (xmin_crn, xmax_crn, ymin_crn, ymax_crn)

    @classmethod
    def calc_bbox_with_extrema_coords(cls, coords: list[Vector]) -> "tuple[BBox, list[Vector]]":
        xmin = math.inf
        xmax = -math.inf
        ymin = math.inf
        ymax = -math.inf
        xmin_co = xmax_co = ymin_co = ymax_co = coords[0]

        for co in coords:
            x, y = co
            if x < xmin:
                xmin = x
                xmin_co = co
            if x > xmax:
                xmax = x
                xmax_co = co
            if co.y < ymin:
                ymin = y
                ymin_co = co
            if co.y > ymax:
                ymax = y
                ymax_co = co

        return cls(xmin, xmax, ymin, ymax), [xmin_co, xmax_co, ymin_co, ymax_co]

    @classmethod
    def calc_bbox_uv_corners(cls, group: typing.Iterable[BMLoop], uv):
        xmin = math.inf
        xmax = -math.inf
        ymin = math.inf
        ymax = -math.inf

        for loop in group:
            x, y = loop[uv].uv
            if xmin > x:
                xmin = x
            if xmax < x:
                xmax = x
            if ymin > y:
                ymin = y
            if ymax < y:
                ymax = y
        return cls(xmin, xmax, ymin, ymax)

    @classmethod
    def init_from_minmax(cls, minimum, maximum):
        bbox = cls(minimum[0], maximum[0], minimum[1], maximum[1])
        bbox.sanitize()
        return bbox

    def __init__(
        self,
        xmin: float = math.inf,
        xmax: float = -math.inf,
        ymin: float = math.inf,
        ymax: float = -math.inf,
    ):
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax

    def __str__(self):
        return f"xmin={self.xmin:.6}, xmax={self.xmax:.6}, ymin={self.ymin:.6}, ymax={self.ymax:.6}, width={self.width:.6}, height={self.height:.6}"

    def __repr__(self):
        return str(self)

    @property
    def is_valid(self) -> bool:
        return (self.xmin <= self.xmax) and (self.ymin <= self.ymax)

    def is_valid_for_div(self) -> bool:
        return self.min_length > 0

    @property
    def max(self):
        return Vector((self.xmax, self.ymax))

    @max.setter
    def max(self, val: Vector):
        self.xmax, self.ymax = val

    @property
    def min(self):
        return Vector((self.xmin, self.ymin))

    @min.setter
    def min(self, val: Vector):
        self.xmin, self.ymin = val

    @property
    def left_upper(self):
        return Vector((self.xmin, self.ymax))

    @property
    def left_bottom(self):
        return Vector((self.xmin, self.ymin))

    @property
    def right_bottom(self):
        return Vector((self.xmax, self.ymin))

    @property
    def right_upper(self):
        return Vector((self.xmax, self.ymax))

    @property
    def upper(self):
        return Vector(((self.xmin + self.xmax) * 0.5, self.ymax))

    @property
    def bottom(self):
        return Vector(((self.xmin + self.xmax) * 0.5, self.ymin))

    @property
    def left(self):
        return Vector((self.xmin, (self.ymin + self.ymax) * 0.5))

    @property
    def right(self):
        return Vector((self.xmax, (self.ymin + self.ymax) * 0.5))

    @property
    def center(self):
        return Vector(((self.xmin + self.xmax) * 0.5, (self.ymin + self.ymax) * 0.5))

    def get_tile_start_pos_from_center(self):
        return Vector((floor(self.center_x), floor(self.center_y))).freeze()

    @classmethod
    def from_center(cls, center: Vector | tuple[float, float]):
        xmin = floor(center[0])
        ymin = floor(center[1])
        return cls(xmin, xmin + 1.0, ymin, ymin + 1.0)

    @center.setter
    def center(self, new_center):
        delta = new_center - self.center
        self.move(delta)

    def move(self, delta):
        x, y = delta
        self.xmin += x
        self.xmax += x
        self.ymin += y
        self.ymax += y

    def moved(self, new_center: Vector):
        half_size = (self.max - self.min) * 0.5
        xmin, ymin = new_center - half_size
        xmax, ymax = new_center + half_size
        return BBox(xmin, xmax, ymin, ymax)

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def max_length(self):
        return max(self.width, self.height)

    @property
    def min_length(self):
        return min(self.width, self.height)

    @property
    def half_width(self) -> float:
        return (self.xmax - self.xmin) * 0.5

    @property
    def half_height(self) -> float:
        return (self.ymax - self.ymin) * 0.5

    @property
    def area(self):
        return self.width * self.height

    @property
    def is_empty(self) -> bool:
        return (self.xmax <= self.xmin) or (self.ymax <= self.ymin)

    @property
    def center_x(self) -> float:
        return (self.xmin + self.xmax) * 0.5

    @property
    def center_y(self) -> float:
        return (self.ymin + self.ymax) * 0.5

    @property
    def half_size_x(self) -> float:
        return (self.xmax - self.xmin) * 0.5

    @property
    def half_size_y(self) -> float:
        return (self.ymax - self.ymin) * 0.5

    @property
    def perimetr(self):
        return self.width * 2 + self.height * 2

    @property
    def diagonal(self):
        return math.sqrt(self.width**2 + self.height**2)

    def union(self, other):
        if self.xmin > other.xmin:
            self.xmin = other.xmin
        if self.xmax < other.xmax:
            self.xmax = other.xmax
        if self.ymin > other.ymin:
            self.ymin = other.ymin
        if self.ymax < other.ymax:
            self.ymax = other.ymax
        return self

    def sanitize(self):
        if self.xmin > self.xmax:
            self.xmin, self.xmax = self.xmax, self.xmin
        if self.ymin > self.ymax:
            self.ymin, self.ymax = self.ymax, self.ymin
        # assert self.is_valid
        return self

    def do_minmax_v(self, xy):
        if xy[0] < self.xmin:
            self.xmin = xy[0]
        if xy[0] > self.xmax:
            self.xmax = xy[0]
        if xy[1] < self.ymin:
            self.ymin = xy[1]
        if xy[1] > self.ymax:
            self.ymax = xy[1]

    # TODO: Remove `*.add` method.
    def add(self, co):
        x, y = co
        if self.xmin > x:
            self.xmin = x
        if self.xmax < x:
            self.xmax = x
        if self.ymin > y:
            self.ymin = y
        if self.ymax < y:
            self.ymax = y

    def clamp(self, xmin=0, ymin=0, xmax=1, ymax=1):
        if self.xmin < xmin:
            self.xmin = xmin
        if self.ymin < ymin:
            self.ymin = ymin
        if self.xmax > xmax:
            self.xmax = xmax
        if self.ymax > ymax:
            self.ymax = ymax

    def translate(self, xy: typing.Sequence[float] | Vector):
        self.xmin += xy[0]
        self.ymin += xy[1]
        self.xmax += xy[0]
        self.ymax += xy[1]

    def set_position(self, pos):
        x, y = pos
        self.xmax -= self.xmin - x
        self.ymax -= self.ymin - y
        self.xmin = x
        self.ymin = y

    def rotate_expand(self, angle, aspect=1.0):
        center = self.center
        rot_matrix = Matrix.Rotation(-angle, 2)
        rot_matrix[0][1] = aspect * rot_matrix[0][1]
        rot_matrix[1][0] = rot_matrix[1][0] / aspect

        corner = self.max - center
        corner_rot = corner @ rot_matrix
        corner_max = Vector((abs(corner_rot[0]), abs(corner_rot[1])))

        corner.y *= -1
        corner_rot = corner @ rot_matrix
        corner_max[0] = max(corner_max[0], abs(corner_rot[0]))
        corner_max[1] = max(corner_max[1], abs(corner_rot[1]))

        self.xmin = center[0] - corner_max[0]
        self.xmax = center[0] + corner_max[0]
        self.ymin = center[1] - corner_max[1]
        self.ymax = center[1] + corner_max[1]

        return self

    def rotate_cw(self):  # TODO: Test (not work)
        center = self.center
        x0 = self.xmin - center.x
        y0 = self.ymin - center.y
        x1 = self.xmax - center.x
        y1 = self.ymax - center.y
        self.xmin += center[0] + y0
        self.ymin += center[1] - x0
        self.xmax += center[0] + y1
        self.ymax += center[1] - x1

    def scale(self, scale: Vector | float, pivot: Vector | tuple[float, float] | None = None):
        center = self.center if pivot is None else pivot
        self.xmin, self.ymin = (self.min - center) * scale + center
        self.xmax, self.ymax = (self.max - center) * scale + center

    def resize_x(self, x):
        self.xmin = self.center_x - (x * 0.5)
        self.xmax = self.xmin + x

    def resize_y(self, y):
        self.ymin = self.center_y - (y * 0.5)
        self.ymax = self.ymin + y

    def resize(self, xy: Vector):
        self.xmin = self.center_x - (xy[0] * 0.5)
        self.ymin = self.center_y - (xy[1] * 0.5)
        self.xmax = self.xmin + xy[0]
        self.ymax = self.ymin + xy[1]

    def update(self, coords):
        xmin = self.xmin
        ymin = self.ymin
        xmax = self.xmax
        ymax = self.ymax

        for x, y in coords:
            if x < xmin:
                xmin = x
            if x > xmax:
                xmax = x
            if y < ymin:
                ymin = y
            if y > ymax:
                ymax = y

        self.xmin = xmin
        self.ymin = ymin
        self.xmax = xmax
        self.ymax = ymax

    def isect_x(self, x) -> bool:
        if x < self.xmin:
            return False
        if x > self.xmax:
            return False
        return True

    def isect_y(self, y) -> bool:
        if y < self.ymin:
            return False
        if y > self.ymax:
            return False
        return True

    def isect_pt_v(self, xy: Vector) -> bool:
        if xy[0] < self.xmin:
            return False
        if xy[0] > self.xmax:
            return False
        if xy[1] < self.ymin:
            return False
        if xy[1] > self.ymax:
            return False
        return True

    def isect_triangles(self, tris: list[tuple[Vector, Vector, Vector]]):
        from mathutils.geometry import intersect_tri_tri_2d

        assert tris
        a0, a1, a2, a3, a4, a5 = self.draw_data_tris()
        for b0, b1, b2 in tris:
            if intersect_tri_tri_2d(a0, a1, a2, b0, b1, b2):
                return True
            if intersect_tri_tri_2d(a3, a4, a5, b0, b1, b2):
                return True
        return False

    def isect_island(self, island):
        if not self.isect(island.bbox):
            return False

        if self.is_isect_by_inbetween_axis(island.bbox):
            return True

        from .. import utils
        bvh_tree = utils.BVHTree2D.from_bbox(self)

        if not island.bvh:
            island.bvh = utils.BVHTree2D.from_adv_island(island)

        return bvh_tree.is_overlap(island.bvh)

    def distance(self, pt: Vector | tuple[float, float], aspect_y=1.0, with_center=False) -> float:
        """Return minimal distance to bounds"""
        x, y = pt
        y *= aspect_y

        xmin = self.xmin
        xmax = self.xmax
        ymin = self.ymin * aspect_y
        ymax = self.ymax * aspect_y

        dx = max(xmin - x, 0.0, x - xmax)
        dy = max(ymin - y, 0.0, y - ymax)

        if dx == 0.0 and dy == 0.0:
            # Inner
            if with_center:
                center = Vector((xmin + xmax, ymin + ymax))
                center *= 0.5
                dist_to_center = (Vector((x, y)) - center).length

                return min(x - xmin, xmax - x, y - ymin, ymax - y, dist_to_center)
            else:
                return min(x - xmin, xmax - x, y - ymin, ymax - y)

        # Outer
        return (dx * dx + dy * dy) ** 0.5

    def distance_to_center(self, pt: Vector | tuple[float, float], aspect_y=1.0) -> float:
        asp = Vector((1.0, aspect_y))
        return ((self.center - pt) * asp).length

    def isect_segment(self, s1: Vector, s2: Vector) -> bool:
        from mathutils.geometry import intersect_line_line_2d as ll_isect

        return any(
            (
                ll_isect(s1, s2, self.left_bottom, self.left_upper),
                ll_isect(s1, s2, self.left_upper, self.max),
                ll_isect(s1, s2, self.max, self.right_bottom),
                ll_isect(s1, s2, self.right_bottom, self.left_bottom),
            )
        )  # fmr: skip

    def isect_circle(self, xy: Vector, radius: float) -> bool:
        if self.xmin <= xy.x <= self.xmax:
            dx = 0.0
        else:
            dx = (self.xmin - xy.x) if (xy.x < self.xmin) else (xy.x - self.xmax)

        if self.ymin <= xy.y <= self.ymax:
            dy = 0.0
        else:
            dy = (self.ymin - xy.y) if (xy.y < self.ymin) else (xy.y - self.ymax)

        return dx * dx + dy * dy <= radius * radius

    def transform_pt_v(self, dst: "BBox", xy_src: list[float]) -> list[float]:
        xy_dst = [0.0, 0.0]
        xy_dst[0] = (xy_src[0] - self.xmin) / (self.xmax - self.xmin)
        xy_dst[0] = dst.xmin + ((dst.xmax - dst.xmin) * xy_dst[0])

        xy_dst[1] = (xy_src[1] - self.ymin) / (self.ymax - self.ymin)
        xy_dst[1] = dst.ymin + ((dst.ymax - dst.ymin) * xy_dst[1])

        return xy_dst

    def transform_calc_m4_pivot_min(self, dst: "BBox") -> Matrix:
        matrix = Matrix.Identity(4)
        matrix[0][0] = self.width / dst.width
        matrix[1][1] = self.height / dst.height
        matrix[3][0] = (self.xmin - dst.xmin) * matrix[0][0]
        matrix[3][1] = (self.ymin - dst.ymin) * matrix[1][1]
        return matrix

    def pad(self, pad: Vector | tuple[float, float]):
        """Extend padding"""
        self.xmin -= pad[0]
        self.ymin -= pad[1]
        self.xmax += pad[0]
        self.ymax += pad[1]

    def pad_y(self, boundary_size, pad_min, pad_max):
        assert pad_max >= 0.0
        assert pad_min >= 0.0
        assert boundary_size > 0.0

        total_pad = pad_max + pad_min
        if total_pad == 0.0:
            return

        total_extend = self.width * total_pad / (boundary_size - total_pad)
        self.ymax += total_extend * (pad_max / total_pad)
        self.ymin -= total_extend * (pad_min / total_pad)

    def interp(self, bbox_b: "BBox", fac):
        ifac = 1.0 - fac
        bbox_r = BBox()
        bbox_r.xmin = self.xmin * ifac + bbox_b.xmin * fac
        bbox_r.xmax = self.xmax * ifac + bbox_b.xmax * fac
        bbox_r.ymin = self.ymin * ifac + bbox_b.ymin * fac
        bbox_r.ymax = self.ymax * ifac + bbox_b.ymax * fac
        return bbox_r

    def clamp_pt(self, xy: Vector | tuple[float, float]) -> bool:
        changed = False
        if xy[0] < self.xmin:
            xy[0] = self.xmin
            changed = True

        if xy[0] > self.xmax:
            xy[0] = self.xmax
            changed = True

        if xy[1] < self.ymin:
            xy[1] = self.ymin
            changed = True

        if xy[1] > self.ymax:
            xy[1] = self.ymax
            changed = True

        return changed

    def clamp_other(self, rect_bounds: "BBox", r_xy: Vector | list[float]):
        changed = False

        r_xy[0] = 0.0
        r_xy[1] = 0.0

        if self.xmax > rect_bounds.xmax:
            ofs = rect_bounds.xmax - self.xmax
            self.xmin += ofs
            self.xmax += ofs
            r_xy[0] += ofs
            changed = True

        if self.xmin < rect_bounds.xmin:
            ofs = rect_bounds.xmin - self.xmin
            self.xmin += ofs
            self.xmax += ofs
            r_xy[0] += ofs
            changed = True

        if self.ymin < rect_bounds.ymin:
            ofs = rect_bounds.ymin - self.ymin
            self.ymin += ofs
            self.ymax += ofs
            r_xy[1] += ofs
            changed = True

        if self.ymax > rect_bounds.ymax:
            ofs = rect_bounds.ymax - self.ymax
            self.ymin += ofs
            self.ymax += ofs
            r_xy[1] += ofs
            changed = True

        return changed

    def compare(self, other: "BBox", threshold):
        if abs(self.xmin - other.xmin) < threshold:
            if abs(self.xmax - other.xmax) < threshold:
                if abs(self.ymin - other.ymin) < threshold:
                    if abs(self.ymax - other.ymax) < threshold:
                        return True
        return False

    def overlap(self, other: "BBox") -> bool:
        return not (self.xmax <= other.xmin or other.xmax <= self.xmin
                    or self.ymax <= other.ymin or other.ymax <= self.ymin)  # fmt: skip

    def isect(self, other: "BBox") -> "BBox | None":
        xmin = self.xmin if (self.xmin > other.xmin) else other.xmin
        xmax = self.xmax if (self.xmax < other.xmax) else other.xmax
        ymin = self.ymin if (self.ymin > other.ymin) else other.ymin
        ymax = self.ymax if (self.ymax < other.ymax) else other.ymax

        if xmax >= xmin and ymax >= ymin:
            return BBox(xmin, xmax, ymin, ymax)
        return None

    def is_isect(self, other: "BBox") -> bool:
        xmin = self.xmin if (self.xmin > other.xmin) else other.xmin
        xmax = self.xmax if (self.xmax < other.xmax) else other.xmax
        ymin = self.ymin if (self.ymin > other.ymin) else other.ymin
        ymax = self.ymax if (self.ymax < other.ymax) else other.ymax

        return xmax >= xmin and ymax >= ymin

    def is_isect_across(self, other: "BBox") -> bool:
        """
        Usefully for insect island `dirt` bbox with other island `dirt` bbox (from linked faces).

        If `width` is less than `other width` and lies between the x-axes,
        and the endpoints on the y-axis lie outside the other y-axis,
        then this guarantees that the lines and triangles will intersect.

        Allows avoiding calculations BVHTree2D.
        """
        #       -----------
        #       |         |
        #       |         |
        #    -----------------
        #    |               |   /\
        #    |               |   ||
        #    |               |   \/
        #    -----------------
        #       |         |
        #       |         |
        #       -----------
        #           <->

        # `self` is inner by `x`, and bidirectional outer by `y`.
        inbetween_by_x = other.isect_x(self.xmin) and other.isect_x(self.xmax)
        if inbetween_by_x:
            outer_by_y = (self.ymin <= other.ymin) and (other.ymax <= self.ymax)
            if outer_by_y:
                return True

        # `other` is inner by `x`, and bidirectional outer by `y`.
        inbetween_by_x = self.isect_x(other.xmin) and self.isect_x(other.xmax)
        if inbetween_by_x:
            outer_by_y = (other.ymin <= self.ymin) and (self.ymax <= other.ymax)
            if outer_by_y:
                return True
        return False

    def is_isect_by_inbetween_axis(self, other: "BBox"):
        """ Usefully for insect clean bbox (box select. trim, etc.)
        with `dirt` bbox from lines or tris (from linked lines/tris).

        Allows avoiding calculations BVHTree2D.
        """
        if self.isect_x(other.xmin) and self.isect_x(other.xmax):
            return True
        if self.isect_y(other.ymin) and self.isect_y(other.ymax):
            return True
        return False

    def isect_rect_y(self, other: "BBox") -> "tuple[float, float] | None":
        ymin = self.ymin if (self.ymin > other.ymin) else other.ymin
        ymax = self.ymax if (self.ymax < other.ymax) else other.ymax

        if ymax >= ymin:
            return ymin, ymax
        return None

    def isect_rect_x(self, other: "BBox") -> "tuple[float, float] | None":
        xmin = self.xmin if (self.xmin > other.xmin) else other.xmin
        xmax = self.xmax if (self.xmax < other.xmax) else other.xmax

        if xmax >= xmin:
            return xmin, xmax
        return None

    @property
    def aspect(self):
        min_length = self.min_length

        if not min_length:
            return 0.0
        return self.max_length / min_length

    def draw_data_verts(self):
        return [self.min, self.left_upper, self.max, self.right_bottom]

    def draw_data_lines(self):
        lb = self.min
        lu = self.left_upper
        ru = self.max
        rb = self.right_bottom
        return [lb, lu, lu, ru, ru, rb, rb, lb]

    def draw_data_tris(self):
        lb = self.min
        lu = self.left_upper
        ru = self.max
        rb = self.right_bottom
        return [lu, lb, rb, lu, rb, ru]

    def pixel_snap(self, size_x, size_y):
        self.xmin = int(self.xmin * size_x) / size_x
        self.xmax = int((self.xmax * size_x) + 0.999999) / size_x

        self.ymin = int(self.ymin * size_y) / size_y
        self.ymax = int((self.ymax * size_y) + 0.999999) / size_y

    def copy(self):
        return copy.copy(self)

    def __contains__(self, pt_or_bbox) -> bool:
        if isinstance(pt_or_bbox, BBox):
            bbox = pt_or_bbox
            return ((self.xmin <= bbox.xmin) and (self.xmax >= bbox.xmax)
                     and (self.ymin <= bbox.ymin) and (self.ymax >= bbox.ymax))  # fmt: skip

        x, y = pt_or_bbox
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax

    def __eq__(self, other: "BBox"):
        if not isinstance(other, BBox):
            return NotImplemented
        return self.min == other.min and self.max == other.max

    def __hash__(self):
        return hash(self.xmin + self.ymin + self.xmax + self.ymax)

    def __and__(self, other: "BBox"):
        return self.isect(other)

    def __or__(self, other: "BBox"):
        return self.union(other)


class BBox3D:
    def __init__(self, xyz_min=Vector((-inf, -inf, -inf)), xyz_max=Vector((inf, inf, inf))):
        self.min = xyz_min
        self.max = xyz_max

    @classmethod
    def from_umesh(cls, umesh, *, from_original_bbox=False):
        """ Get bounds with avoid shape keys."""
        if from_original_bbox:
            return cls(Vector(umesh.obj.bound_box[0]), Vector(umesh.obj.bound_box[6]))
        return cls.calc_bbox(v.co for v in umesh.obj.data.vertices)

    def to_bbox_2d(self, axis: typing.Literal["x", "y", "z"]):
        if axis == "z":
            return BBox(self.min.x, self.max.x, self.min.y, self.max.y)
        elif axis == "x":
            return BBox(self.min.y, self.max.y, self.min.z, self.max.z)
        else:
            return BBox(self.min.x, self.max.x, self.min.z, self.max.z)

    @classmethod
    def calc_bbox(cls, coords):
        xmin = math.inf
        xmax = -math.inf
        ymin = math.inf
        ymax = -math.inf
        zmin = math.inf
        zmax = -math.inf

        for x, y, z in coords:
            if xmin > x:
                xmin = x
            if xmax < x:
                xmax = x
            if ymin > y:
                ymin = y
            if ymax < y:
                ymax = y

            if zmin > z:
                zmin = z
            if zmax < z:
                zmax = z

        return cls(Vector((xmin, ymin, zmin)), Vector((xmax, ymax, zmax)))
