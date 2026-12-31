/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "BLI_heap.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"
#include "BLI_polyfill_2d_beautify.hh"

#include "BLI_math_vector.hh"
#include "bbox.hh"
#include "segment.hh"
#include "utils/umath.hh"

#include <BLI_math_angle_types.hh>
#include <BLI_math_constants.hh>
#include <BLI_math_geom_c.hh>
#include <BLI_sys_types.hh>
#include <BLI_vector.hh>
#include <algorithm>
#include <bmesh_class.hh>
#include <cassert>
#include <generator>
#include <intern/math_geom_inline.cc>
#include <iostream>
#include <ranges>
#include <utils/bm_tag.hh>

const float ANGLE_EPS = float(math::AngleRadian::from_degree(0.5f));
const float AREA_EPS = 0.00001;

/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "BLI_math_vector_types.hh"

#include "umesh.hh"

struct AdvLine {
  AdvLine *next;
  AdvLine *prev;
  float2 a;
  float2 b;
  float2 vec;
  int idx;
  bool tag;
  bool is_reducible_angle;

  AdvLine(float2 a, float2 b, int idx)
      : next(this), prev(this), a(a), b(b), idx(idx), tag(false), is_reducible_angle(false)
  {
    vec = math::normalize(b - a);
  }

  /* Methods. */
  float angle(AdvLine *other)
  {
    return univ::angle(this->vec, other->vec);
  }

  float angle_signed(AdvLine *other)
  {
    return univ::angle_signed(this->vec, other->vec);
  }

  inline void update_vec()
  {
    this->vec = math::normalize(this->b - this->a);
  }
  inline float length()
  {
    return math::distance(this->a, this->b);
  }

  inline float length_squared()
  {
    return math::distance_squared(this->a, this->b);
  }

  inline void bna(float2 &pt)
  {
    this->b = pt;
    this->next->a = pt;
  }

  inline void calc_reducible_angle()
  {
    this->is_reducible_angle = this->angle_signed(this->next) > 0.0f;
  }
  inline void update_reducible_angle_status()
  {
    if (this == this->next) {
      this->is_reducible_angle = false;
      return;
    }

    this->calc_reducible_angle();
    this->next->calc_reducible_angle();
    this->prev->calc_reducible_angle();
  }

  inline bool isect_with_prolongation(AdvLine *other,
                                      float offset,
                                      float *r_isect,
                                      const float multiplayer = 2.0f)
  {
    offset *= multiplayer;
    return isect_seg_seg_v2_point(this->a,
                                  this->b + (this->vec * offset),
                                  other->a - (other->vec * offset),
                                  other->b,
                                  r_isect) == 1;
  }

  inline bool isect_with_first_prolongation(AdvLine *other,
                                            float offset,
                                            float *r_isect,
                                            const float multiplayer = 2.0f)
  {
    offset *= multiplayer;
    return isect_seg_seg_v2_point(
               this->a, this->b + (this->vec * offset), other->a, other->b, r_isect) == 1;
  }

  inline bool isect_with_second_prolongation(AdvLine *other,
                                             float offset,
                                             float *r_isect,
                                             const float multiplayer = 2.0f)
  {
    offset *= multiplayer;
    return isect_seg_seg_v2_point(
               this->a, this->b, other->a - (other->vec * offset), other->b, r_isect) == 1;
  }

  inline bool isect(AdvLine *other, float *r_isect)
  {
    return isect_seg_seg_v2_point(this->a, this->b, other->a, other->b, r_isect) == 1;
  }

  inline void collapse_to_next()
  {
    AdvLine *nxt = this->next;
    assert(this != nxt);
    this->b = nxt->b;

    this->next = nxt->next;
    this->next->prev = this;

    this->update_vec();
    this->update_reducible_angle_status();

    nxt->next = nullptr;
    nxt->prev = nullptr;
  }

  inline void collapse_to_next_simple()
  {
    AdvLine *nxt = this->next;
    assert(this != nxt);
    this->b = nxt->b;

    this->next = nxt->next;
    this->next->prev = this;

    nxt->next = nullptr;
    nxt->prev = nullptr;
  }

  inline void collapse_to_prev()
  {
    AdvLine *prev = this->prev;
    assert(this != prev);
    this->a = prev->a;

    this->prev = prev->prev;
    this->prev->next = this;

    this->update_vec();
    this->update_reducible_angle_status();

    prev->next = nullptr;
    prev->prev = nullptr;
  }

  inline void collapse_to_next_with_bna(float2 co)
  {
    AdvLine *tmp_nxt = this->next;
    assert(this != tmp_nxt);

    AdvLine *nxt = tmp_nxt->next;
    tmp_nxt->next = nullptr;
    tmp_nxt->prev = nullptr;

    this->b = co;
    this->next = nxt;
    this->update_vec();

    nxt->a = co;
    nxt->prev = this;
    nxt->update_vec();

    this->update_reducible_angle_status();
  }

  inline int size()
  {
    int n = 1;
    AdvLine *line = this;
    for (;;) {
      AdvLine *next_elem = line->next;
      if (next_elem == this) {
        break;
      }

      n += 1;
      line = next_elem;
    }
    return n;
  }
  inline std::generator<AdvLine *> lines_iter()
  {
    co_yield this;

    AdvLine *line = this->next;
    while (line != this) {
      co_yield line;
      line = line->next;
    }
    assert(this->next != nullptr);
    assert(this->prev != nullptr);
  }

  inline void reduce_by_angle_until_break()
  {
    float2 vec = this->vec;
    for (;;) {
      float angle = univ::angle(vec, this->next->vec);
      if (univ::isclose(angle, 0.0f, ANGLE_EPS)) {
        if (this == this->next) {
          return;
        }
        this->collapse_to_next();
      }
      else {
        break;
      }
    }

    for (;;) {
      float angle = univ::angle(vec, this->prev->vec);
      if (univ::isclose(angle, 0.0, ANGLE_EPS)) {
        if (this == this->prev) {
          return;
        }
        this->collapse_to_prev();
      }
      else {
        return;
      }
    }
  }

  inline bool size_less_then(const int size)
  {
    int i = 1;
    for (auto _ : this->lines_iter()) {
      if (size < i) {
        return false;
      }
      i++;
    }
    return true;
  }

  inline void offset_line_with_prolongation(float offset)
  {
    float2 n = math::orthogonal(this->vec);
    n *= offset;

    this->a += n;
    this->b += n;

    this->a += vec * offset;
    this->b -= vec * offset;
  }

  bool point_is_left(float2 c)
  {
    return math::cross(this->b - this->a, c - this->a) > 0.0f;
  }
};

/*
 * Padding2D.
 */
struct PaddingData {
  AdvLine *line;
  bool is_outer;
  bool is_flipped;
  char _pad[2];
  float seg_signed_area_uv;
};

struct Padding2D {
  static void extract_data_padding_2d(UMesh *umesh,
                                      float pad,
                                      float2 *r_tris,
                                      int &r_tris_size,
                                      float2 *r_lines,
                                      int &r_lines_size)
  {
    auto extract_data_padding_2d_ex = [&]<bool use_aspect>() {
      if (umesh->is_full_face_selected()) {
        Padding2D::extract_data_padding_2d_ex<VisibleType::FullSelected, use_aspect>(
            umesh, pad, r_tris, r_tris_size, r_lines, r_lines_size);
      }
      else if (umesh->sync) {
        Padding2D::extract_data_padding_2d_ex<VisibleType::Sync, use_aspect>(
            umesh, pad, r_tris, r_tris_size, r_lines, r_lines_size);
      }
      else {
        Padding2D::extract_data_padding_2d_ex<VisibleType::NonSync, use_aspect>(
            umesh, pad, r_tris, r_tris_size, r_lines, r_lines_size);
      }
    };

    if (umesh->aspect == 1.0f) {
      extract_data_padding_2d_ex.template operator()<false>();
      // extract_data_padding_2d_ex.template operator()<true>();
    }
    else {
      extract_data_padding_2d_ex.template operator()<true>();
    }
  };

  template<VisibleType VT, bool use_aspect>
  static void extract_data_padding_2d_ex(UMesh *umesh,
                                         float pad,
                                         float2 *r_tris,
                                         int &r_tris_size,
                                         float2 *r_lines,
                                         int &r_lines_size)
  {
    if constexpr (use_aspect) {
      if (umesh->aspect < 1.0f) {
        pad *= umesh->aspect;
      }
    }

    MemArena *arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, "param polyfill arena");
    Heap *heap = BLI_heap_new_ex(BLI_POLYFILL_ALLOC_NGON_RESERVE);

    /* Buffer for original points. */
    Vector<float2> circular_points = Vector<float2>();
    circular_points.reserve(umesh->bm->totloop * 2);

    /* Buffer for lines. */
    Vector<AdvLine> adv_lines = Vector<AdvLine>();
    adv_lines.reserve(umesh->bm->totloop * 2);

    for (auto seg_it : Segments::from_all_border_corners_fast_iter<VT>(umesh)) {
      adv_lines.clear();
      circular_points.clear();
      PaddingData padding_data =
          Padding2D::get_initialized_lines_from_reduced_segment_by_angle<use_aspect>(
              std::move(seg_it), umesh, circular_points, adv_lines);

      AdvLine *line = padding_data.line;
      /* Zero length or non-manifold case. */
      if (line == nullptr) {
        if (circular_points.size() != 0) {
          BBox bb = BBox::calc_bbox(circular_points);
          bb.pad(float2(pad, pad));

          for (float2 co : bb.get_tris_draw_data()) {
            r_tris[r_tris_size++] = co;
          }
          for (float2 co : bb.get_lines_draw_data()) {
            r_lines[r_lines_size++] = co;
          }
          continue;
        }
        continue;
      }

      if (!univ::isclose(padding_data.seg_signed_area_uv, 0.0f, AREA_EPS)) {
        line = reduce(line, pad, padding_data.is_outer, padding_data.is_flipped, 1.6f);
      }

      /* Filled case. */
      if (!padding_data.is_outer) {
        /* After the reduce operation, there may be 4 (or possibly more) lines
         * left that have not been reduced because the sign has changed. */
        if (line->size_less_then(3)) {
          polyfill_add_to_buffer_2d(circular_points, r_tris, r_tris_size, arena, heap);
          continue;
        }

        if (std::ranges::all_of(line->lines_iter(),
                                [](const auto &l) { return !l->is_reducible_angle; }))
        {
          float new_signed_area = 0.0f;
          for (AdvLine *l : line->lines_iter()) {
            new_signed_area += math::cross(l->a, l->b);
          }
          if ((padding_data.seg_signed_area_uv < 0.0f) != (new_signed_area < 0.0f)) {
            polyfill_add_to_buffer_2d(circular_points, r_tris, r_tris_size, arena, heap);
            continue;
          }
        }
      }

      for (AdvLine *l : line->lines_iter()) {
        l->offset_line_with_prolongation(-pad);
      }

      line = final_clip_from_offset_lines(
          line, pad, padding_data.is_outer, padding_data.seg_signed_area_uv);

      if (!padding_data.is_outer) {
        if (line->size_less_then(3)) {
          polyfill_add_to_buffer_2d(circular_points, r_tris, r_tris_size, arena, heap);
          continue;
        }
        else {
          // Fill holes, if it messy, called flipped `faces`.
          float new_area = 0.0f;
          for (AdvLine *l : line->lines_iter()) {
            new_area += math::cross(l->a, l->b);
            new_area += math::cross(l->b, l->next->a);
          }

          if ((padding_data.seg_signed_area_uv <= 0.0) != (new_area <= 0.0)) {
            polyfill_add_to_buffer_2d(circular_points, r_tris, r_tris_size, arena, heap);
            continue;
          }
        }
      }

      if constexpr (use_aspect) {
        float2 aspect_mul = {1.0f / umesh->aspect, 1.0f};
        for (AdvLine *l : line->lines_iter()) {
          l->a *= aspect_mul;
          l->b *= aspect_mul;
        }
      }

      fill_lines_and_tris_from_segment(
          line, circular_points, r_tris, r_tris_size, r_lines, r_lines_size, arena, heap);
    }

    BLI_memarena_free(arena);
    arena = nullptr;
    BLI_heap_free(heap, nullptr);
    heap = nullptr;
  }

  /*
   * This method combines lazy reduction of the segment (remove co-planars) with parallel
   * calculation of the area to detect flips. It also initializes AdvLine. All of this is combined
   * to maximize cache locality.
   */

  template<bool use_aspect>
  static PaddingData get_initialized_lines_from_reduced_segment_by_angle(
      std::generator<BMLoop *> seg_it,
      UMesh *umesh,
      Vector<float2> &circular_points,
      Vector<AdvLine> &adv_lines)
  {
    const int uv = umesh->uv;
    float seg_signed_uv_area = 0.0f;
    float face_signed_uv_area = 0.0f;

    float2 a;
    float2 b;
    float2 curr_diff;

    bool appended_without_check_crn_diff = false;
    float2 next_diff;

    BMLoop *crn = nullptr;
    BMLoop *crn_next = nullptr;

    for (auto it = seg_it.begin(); it != seg_it.end();) {
      crn = *it;
      it++;

      if (appended_without_check_crn_diff == true) {
        /*Skip flat or zero length `crn` and use prev diff.*/
        float2 a_ = get_uv_co(crn, uv);
        curr_diff = get_uv_co(crn->next, uv) - a_;
        float angle = univ::angle(curr_diff, next_diff);

        if (univ::isclose(angle, 0.0, ANGLE_EPS)) {
          curr_diff = next_diff;
        }
        else {
          a = a_;
          seg_signed_uv_area += math::cross(b, a);
          circular_points.append_unchecked(a);
        }
        appended_without_check_crn_diff = false;
      }
      else {
        a = get_uv_co(crn, uv);
        b = get_uv_co(crn->next, uv);
        curr_diff = b - a;
        circular_points.append_unchecked(a);

        /*
         * Computing UV face areas is too expensive for this purpose, so the area is
         * estimated using a single triangle. # Also, the area is not calculated for every single
         * iteration. # NOTE: Calculating the area using `a`, `b`, and `c` in other places leads to
         * an incorrect result due to gaps.
         */
        float2 c = get_uv_co(crn->next->next, uv);
        face_signed_uv_area += math::cross(b - a, c - a);
      }

      while (it != seg_it.end()) {
        crn_next = *it;
        it++;

        b = get_uv_co(crn_next, uv);
        next_diff = get_uv_co(crn_next->next, uv) - b;

        /* Skip flat or zero length `crn`. */
        float angle = univ::angle(curr_diff, next_diff);
        if (univ::isclose(angle, 0.0f, ANGLE_EPS)) {
          if (univ::isclose(math::length(curr_diff), 0.0f, AREA_EPS)) {
            curr_diff = next_diff;
          }
        }
        else {
          circular_points.append_unchecked(b);
          seg_signed_uv_area += math::cross(a, b);
          a = b;
          appended_without_check_crn_diff = true;
          break;
        }
      }
    }

    face_signed_uv_area *= 0.5f;

    PaddingData padding_data = PaddingData{
        .line = nullptr, .is_outer = false, .is_flipped = false, .seg_signed_area_uv = 0.0f};

    int size = circular_points.size();
    if (size >= 3) {
      /* Keep crn with a length of zero or delete the flat one.*/

      seg_signed_uv_area += math::cross(circular_points.last(), circular_points.first());
      float2 first_diff = circular_points.first() - circular_points[1];
      float2 last_diff = circular_points.last() - circular_points.first();
      float angle = univ::angle(first_diff, last_diff);

      if (univ::isclose(angle, 0.0, ANGLE_EPS)) [[likely]] {
        float length = math::length(first_diff);
        if (!univ::isclose(length, 0.0f, AREA_EPS)) {
          circular_points[0] = circular_points.pop_last();
          if (size == 3) {
            // circular_points.clear();
            return padding_data;
          }
        }
      }
    }
    else {
      if (size == 1) {
        assert(crn != nullptr);
        circular_points.append_unchecked(get_uv_co(crn->next, uv));
        if (math::is_equal(circular_points[0], circular_points[1], AREA_EPS)) {
          // circular_points.clear();
          return padding_data;
        }
        /* For outering, for avoid incorrect size in `polyfill_beautify`. */
        face_signed_uv_area = 1.0f;
        seg_signed_uv_area = 1.0f;
      }
      else if (size == 2) {
        assert(crn_next != nullptr);
        circular_points.append_unchecked(get_uv_co(crn_next->next, uv));
        if (univ::all_equal(circular_points) ||
            (math::is_equal(circular_points[1], circular_points[2], AREA_EPS)))
        {
          // circular_points.clear();
          return padding_data;
        }
        face_signed_uv_area = 1.0f;
        seg_signed_uv_area = 0.0f;
      }
      else {
        return padding_data;
      }
    }

    bool island_is_flipped = face_signed_uv_area < 0.0;
    bool is_outer = (seg_signed_uv_area < 0.0) == island_is_flipped;

    /*Init lines.*/

    /* Zero inner (by area) to outer. */
    if (!is_outer) {
      if (univ::isclose(seg_signed_uv_area, 0.0, AREA_EPS)) {
        is_outer = true;
        island_is_flipped = true;
      }
    }

    if (island_is_flipped) {
      /*Normalize direction.*/
      seg_signed_uv_area = -seg_signed_uv_area;
      std::ranges::reverse(circular_points);
    }

    /* Get new size, after appends. */
    size = circular_points.size();
    assert(size >= 2);

    [[maybe_unused]] float2 aspect_mul = float2{umesh->aspect, 1.0};

    for (int i = 0; i < size; i++) {
      float2 a = circular_points[i];
      float2 b = circular_points[(i + 1) % size];

      if constexpr (use_aspect) {
        a *= aspect_mul;
        b *= aspect_mul;
      }

      adv_lines.append_unchecked_as(a, b, i);

      if (i != 0) {
        AdvLine &prev_line = adv_lines[i - 1];
        AdvLine &next_line = adv_lines[i];
        prev_line.next = &next_line;
        next_line.prev = &prev_line;
        prev_line.calc_reducible_angle();
      }
    }
    adv_lines.last().next = &adv_lines.first();
    adv_lines.first().prev = &adv_lines.last();
    adv_lines.last().calc_reducible_angle();

    return PaddingData{.line = &adv_lines.first(),
                       .is_outer = is_outer,
                       .is_flipped = island_is_flipped,
                       .seg_signed_area_uv = seg_signed_uv_area};
  }

  static AdvLine *reduce(
      AdvLine *line, float offset, bool is_outer, bool is_flipped, float offs_mult)
  {
    if (!is_outer) {
      offset *= offs_mult;
    }

    line = reduce_by_two_length(line, offset);
    line = reduce_small_sharp_edges_by_two_step(line, offset, is_flipped);
    line = reduce_by_length(line, offset * 0.8f);
    line = reduce_by_endpoints_distance(line, offset);
    return line;
  }

  static AdvLine *reduce_by_two_length(AdvLine *first, float offset)
  {
    if (first == first->next) {
      return first;
    }
    for (;;) {
      bool is_collapsed = false;

      for (AdvLine *l1 : first->lines_iter()) {
        if (!l1->is_reducible_angle) {
          continue;
        }
        if (l1->length() <= offset) {
          AdvLine *l2 = l1->next;
          if (l2->length() <= offset) {

            AdvLine *l3 = l2->next;
            if (l3->is_reducible_angle and l3->length() <= offset) {
              float2 mid_value = math::midpoint(l3->a, l3->b);
              l1->collapse_to_next_with_bna(mid_value);
            }
            else {
              l1->collapse_to_next();
            }
            l1->reduce_by_angle_until_break();

            if (l1 == l1->next) {
              return l1;
            }

            first = l1->next;
            is_collapsed = true;
            break;
          }
        }
      }

      if (!is_collapsed) {
        return first;
      }
    }
  }

  static AdvLine *reduce_by_length(AdvLine *first, float offset)
  {
    /* Collapse by single length.*/
    if (first == first->next) {
      return first;
    }

    float2 isect;
    for (;;) {
      bool is_collapsed = false;

      for (AdvLine *l1 : first->lines_iter()) {
        /*TODO: Reduce length like in two endpoints, with intersects.*/
        /*TODO: Add prolongate isect, if `l2->is_reducible_angle` and not `is_outer`.*/

        if (!l1->is_reducible_angle) {
          continue;
        }

        AdvLine *l2 = l1->next;
        if (l2->length() > offset) {
          continue;
        }

        /*
         * If collapse edges is simply applied here, it may collapse multiple times and create an
         * unattractive bevel on the inner segments. If subsequent edges are subject to this kind
         * of collapse, first try to reduce them.
         *
         *                   *
         *                 /    l4
         *               *
         *      l2    /    l3
         *   *  _  *
         *   |
         *   |
         *   |
         *   | l1
         *   |
         *   |
         */
        AdvLine *l3 = l2->next;
        if ((l1->length() > offset) and (l1 != l3)) {
          if (l3->length() <= offset) {
            AdvLine *l4 = l3->next;
            if ((l4->length() <= offset) and (l4 != l1)) {

              /* Collapse with isect or simple collapse.*/
              if (l2->isect_with_prolongation(l4, offset, isect, 2.0)) {
                l2->collapse_to_next_with_bna(isect);
              }
              else {
                l2->collapse_to_next();
                l1->reduce_by_angle_until_break();
              }
            }
            else {
              /* Simple collapse.*/
              l2->collapse_to_next();
              l1->reduce_by_angle_until_break();
            }
            first = l1;
            is_collapsed = true;
            break;
          }
          /* If `l3` is long, then collapse by angle.*/
          else if (!l2->is_reducible_angle) {
            float angle = l2->angle(l3);
            if (angle <= DEG2RAD(20)) {

              if (l1->isect_with_prolongation(l3, offset, isect)) {
                l1->collapse_to_next_with_bna(isect);

                first = l1;
                is_collapsed = true;
                break;
              }
              else if (angle <= DEG2RAD(5)) {
                l1->collapse_to_next();
                l1->reduce_by_angle_until_break();

                first = l1;
                is_collapsed = true;
                break;
              }
            }
          }
        }

        if (l1 == l2) {
          return l1;
        }

        l1->collapse_to_next();
        l1->reduce_by_angle_until_break();

        if (l1 == l2->next) {
          return l1;
        }

        first = l1->next;
        is_collapsed = true;
        break;
      }

      if (!is_collapsed) {
        return first;
      }
    }
  }

  static AdvLine *reduce_small_sharp_edges_by_two_step(AdvLine *first,
                                                       float offset,
                                                       bool is_flipped)
  {
    float2 isect;
    for (;;) {
      bool is_collapsed = false;

      for (AdvLine *l1 : first->lines_iter()) {
        if (l1->is_reducible_angle) {
          continue;
        }

        AdvLine *l2 = l1->next;
        if (!l2->is_reducible_angle) {
          continue;
        }
        AdvLine *l3 = l2->next;
        if (l1->point_is_left(l3->b) ^ is_flipped) {
          /* Rotate `l3` like `l2` pivot, and prolongated intersect with `l1`, if `l3.b` on left.
           *
           *  *
           *   \
           *     \    l3
           *       \
           *         \
           *           * <- pivot
           *              \
           *                 \
           *            l2     *
           *                   |
           *                   |
           *                   |  l1
           *                   |
           *                   |
           */

          // AdvLine tmp_l3 = AdvLine(l3->a, l3->b, 0);

          // float angle = l2->angle_signed(&tmp_l3);
          ///* Rotate `l3` like `l2`. tmp_l3.update_vec() */
          // Vector<float2 *> to_rotate = Vector<float2 *>({&tmp_l3.b});
          // univ::rotate_2d(to_rotate, angle, tmp_l3.a);

          // if (l1->isect_with_prolongation(&tmp_l3, offset, isect, 2.0f)) {
          //   if (l1 == l3) {
          //     return l1;
          //   }

          //  l1->collapse_to_next_with_bna(isect);
          //  l1->reduce_by_angle_until_break();

          //  first = l1;
          //  is_collapsed = true;
          //  break;
          //}

          /* Intersect with `l1` with `l4`.
           *
           *              l4
           *  * ------------------------
           *    \  l3   *
           *      \     ^
           *        *
           *          \   l2
           *            *
           *            |
           *            |
           *            |  l1
           *            |
           *            |
           */

          AdvLine *l4 = l3->next;

          if (l1->isect_with_first_prolongation(l4, offset, isect, 2.0f)) {
            if ((l1 == l3) or (l1 == l4)) {
              return l1;
            }

            l1->collapse_to_next_simple();
            l1->collapse_to_next_with_bna(isect);

            first = l1;
            is_collapsed = true;
            break;
          }
        }
        else {
          /* Intersect with `l1` with `l3`.
           *
           *              l3
           *   * --------------------* l3.b
           *    \       *
           *      \     ^
           *        \
           *          \   l2
           *            *
           *            |
           *            |
           *            |  l1
           *            |
           *            |
           */

          if (l1->isect_with_first_prolongation(l3, offset, isect, 2.0)) {
            if (l1 == l3) {
              return l1;
            }

            l1->collapse_to_next_with_bna(isect);

            first = l1;
            is_collapsed = true;
            break;
          }

          /* Intersect `l1` to `l4`.
           *
           *        * --------------------*
           *      /     *   l4
           *    /  l3   ^
           *   *
           *    \
           *      \
           *        \   l2
           *          \
           *           *
           *           |
           *           |
           *           |  l1
           *           |
           *           |
           */

          AdvLine *l4 = l3->next;
          if (l1->isect_with_first_prolongation(l4, offset, isect, 1.5)) {
            if ((l1 == l3) or (l1 == l4)) {
              return l1;
            }

            l1->collapse_to_next_simple();
            l1->collapse_to_next_with_bna(isect);
            first = l1;
            is_collapsed = true;
            break;
          }

          /* Intersect `l4` to `l2`.
           *
           *   |
           *   |  l1
           *   |
           *   *
           *    \     l2
           *      \
           *     *  \
           *     ^    *
           *        /
           *      /   l3
           *     *
           *     |
           *     |  l4
           *     |
           */

          if (!l3->is_reducible_angle) {
            if (l2->isect_with_second_prolongation(l4, offset, isect, 2.0)) {
              if ((l1 == l3) or (l1 == l4)) {
                return l1;
              }

              l2->collapse_to_next_with_bna(isect);
              first = l1;
              is_collapsed = true;
              break;
            }
          }
        }
      }
      if (!is_collapsed) {
        return first;
      }
    }
  };

  static AdvLine *reduce_by_endpoints_distance(AdvLine *first, float offset)
  {
    float2 isect;
    for (;;) {
      bool is_collapsed = false;

      for (AdvLine *l1 : first->lines_iter()) {
        AdvLine *l2 = l1->next;
        if (!l2->is_reducible_angle) {
          continue;
        }

        AdvLine *l3 = l2->next;
        if (math::distance(l2->a, l3->b) > offset) {
          continue;
        }

        if (l2 == l3) {
          return first;
        }

        /* A simple collapse can significantly alter the topology.
         * First, check for intersections with the next two edges to achieve more stable results.*/
        if (!l1->is_reducible_angle and (l1 != l3)) {
          /* Isect with `l3`.
           *   *
           *   |\
           *   | \*<     *---------------------  <= l1
           *   |  \     /
           *   | l3\   / l2
           *   |    \ /
           *   |     *
           *   |
           *   | l4
           *   |
           */

          if (l1->isect_with_first_prolongation(l3, offset, isect)) {
            l1->collapse_to_next_with_bna(isect);
            l1->reduce_by_angle_until_break();

            /* Collapse new, small reducible `l2` by length.*/
            first = l1->next;
            if (first->is_reducible_angle and (first->length() <= offset)) {
              if (first != first->next) {
                first->collapse_to_next();
              }
            }
            is_collapsed = true;
            break;
          }

          /* Isect with l4. Remove two edges.
           *   |
           *   | l4
           *   |
           *   | *<            *---------------------  <= l1
           *   |              /
           *   *            /
           *    \         /
           *   l3 \     / l2
           *        \ /
           *         *
           */

          AdvLine *l4 = l3->next;

          if (l1->isect_with_first_prolongation(l4, offset, isect) and (l1 != l4)) {
            l1->collapse_to_next_simple();
            l1->collapse_to_next_with_bna(isect);

            /*Collapse small length.*/
            first = l1->next;
            if (first->is_reducible_angle and (first->length() <= offset)) {
              if (first != first->next) {
                first->collapse_to_next();
                first->reduce_by_angle_until_break();
              }
            }
            is_collapsed = true;
            break;
          }
        }

        l2->collapse_to_next();
        l2->reduce_by_angle_until_break();

        first = l2;
        is_collapsed = true;
        break;
      }

      if (!is_collapsed) {
        return first;
      }
    }
  };

  static inline AdvLine *final_clip_from_offset_lines(AdvLine *lead_line,
                                                      float offset,
                                                      bool is_outer,
                                                      float seg_signed_area_uv)
  {
    bool has_potential_self_isect = false;
    for (AdvLine *line : lead_line->lines_iter()) {
      float2 isect;
      if (line->isect_with_prolongation(line->next, offset, isect)) {
        line->bna(isect);
      }
      else if (line->is_reducible_angle) {
        has_potential_self_isect = true;
      }
    }
    if ((!has_potential_self_isect) || (univ::isclose(seg_signed_area_uv, 0.0f, AREA_EPS))) {
      return lead_line;
    }

    /* Get max length elem for more stability. */
    for (AdvLine *line : lead_line->lines_iter()) {
      if (line->length_squared() > lead_line->length_squared()) {
        lead_line = line;
      }
    }

    int size = lead_line->size();
    for (;;) {
      bool is_collapsed = false;
      for (AdvLine *first_line : lead_line->lines_iter()) {
        if (first_line->tag) {
          continue;
        }
        AdvLine *first_line_n = first_line->next;
        Vector<AdvLine *, 128> next_lines;
        bool do_break = false;

        int max_steps = std::min(is_outer ? size - 4 : size - 2, 10);
        max_steps = std::max(0, max_steps);
        for (AdvLine *isect_line : first_line->lines_iter() | std::views::take(max_steps)) {
          if (isect_line == first_line) {
            continue;
          }
          next_lines.append(isect_line);
          if (isect_line == first_line_n) {
            continue;
          }
          /* Full iterated, break. */
          if (isect_line->next == first_line) {
            break;
          }
          float2 isect;
          if (first_line->isect(isect_line, isect)) {
            Vector<float2> points_a = {isect, first_line->b};
            for (AdvLine *inner_line : next_lines) {
              points_a.append(inner_line->a);
              points_a.append(inner_line->b);
              points_a.remove_last();
            };
            /*
             * Check the intersection `n` steps ahead. If the segment has a positive
             * signed area, remove the corresponding parts.
             *
             * Intersections alone are not sufficient for
             * removal without checking the signed area, as they may represent valid segments.
             *
             * Intersections are still needed for users, for visual analysis.
             */
            float signed_area = univ::calc_signed_area_uv_from_points(points_a);

            if (signed_area >= 0.0f) {
              for (auto _ : std::views::iota(0, next_lines.size() - 1)) {
                size -= 1;
                first_line->collapse_to_next_simple();
              }
              first_line->bna(isect);

              first_line->next->tag = true;
              lead_line = first_line->next->next;
            }
            else {
              lead_line = lead_line->next;
            }

            is_collapsed = true;
            do_break = true;
            break;
          }
        }
        first_line->tag = true;
        if (do_break) {
          break;
        }
      }
      if (!is_collapsed) {
        break;
      }
    }
    return lead_line;
  };

  static void polyfill_add_to_buffer_2d(
      Vector<float2> &projverts, float2 *r_tris, int &r_tris_size, MemArena *arena, Heap *heap)
  {
    assert(projverts.size() >= 3);

    uint nfilltri = projverts.size() - 2;

    uint(*tris)[3] = static_cast<uint(*)[3]>(
        BLI_memarena_alloc(arena, sizeof(*tris) * size_t(nfilltri)));

    BLI_polyfill_calc_arena(
        reinterpret_cast<float (*)[2]>(projverts.data()), projverts.size(), 1, tris, arena);
    BLI_polyfill_beautify(
        reinterpret_cast<float (*)[2]>(projverts.data()), projverts.size(), tris, arena, heap);

    for (int j = 0; j < nfilltri; j++) {
      uint *tri = tris[j];

      r_tris[r_tris_size++] = projverts[tri[0]];
      r_tris[r_tris_size++] = projverts[tri[1]];
      r_tris[r_tris_size++] = projverts[tri[2]];
    }

    BLI_memarena_clear(arena);
  }

  inline static void fill_lines_and_tris_from_segment(AdvLine *line,
                                                      Vector<float2> &circular_points,
                                                      float2 *r_tris,
                                                      int &r_tris_size,
                                                      float2 *r_lines,
                                                      int &r_lines_size,
                                                      MemArena *arena,
                                                      Heap *heap)
  {
    float2 a;
    float2 b;
    float2 c;
    float2 d;

    for (AdvLine *l : line->lines_iter()) {
      a = l->a;
      b = l->b;

      r_lines[r_lines_size++] = a;
      r_lines[r_lines_size++] = b;

      c = l->next->a;
      /* Non-linked case.*/
      if (b != c) {
        r_lines[r_lines_size++] = b;
        r_lines[r_lines_size++] = c;

        r_tris[r_tris_size++] = b;
        r_tris[r_tris_size++] = circular_points[l->next->idx];
        r_tris[r_tris_size++] = c;
      }
      if (l->idx + 1 == l->next->idx) {
        /* Add quad. */
        c = circular_points[l->idx];
        d = circular_points[l->next->idx];

        r_tris[r_tris_size++] = c;
        r_tris[r_tris_size++] = b;
        r_tris[r_tris_size++] = a;

        r_tris[r_tris_size++] = c;
        r_tris[r_tris_size++] = d;
        r_tris[r_tris_size++] = b;
      }
      else if (l->idx < l->next->idx) {
        Vector<float2> points_slice;
        for (int i = l->idx; i <= l->next->idx; i++) {
          points_slice.append(circular_points[i]);
        }
        points_slice.append(b);
        points_slice.append(a);
        polyfill_add_to_buffer_2d(points_slice, r_tris, r_tris_size, arena, heap);
      }
      else {
        if ((l->next->idx == 0) && (l->idx == (circular_points.size() - 1))) {
          /* Add quad. */
          c = circular_points[l->idx];
          d = circular_points[l->next->idx];

          r_tris[r_tris_size++] = c;
          r_tris[r_tris_size++] = b;
          r_tris[r_tris_size++] = a;

          r_tris[r_tris_size++] = c;
          r_tris[r_tris_size++] = d;
          r_tris[r_tris_size++] = b;
        }
        else {
          Vector<float2> points_slice;
          for (int i = l->idx; i < circular_points.size(); i++) {
            points_slice.append(circular_points[i]);
          }
          for (int i = 0; i <= l->next->idx; i++) {
            points_slice.append(circular_points[i]);
          }
          points_slice.append(b);
          points_slice.append(a);
          polyfill_add_to_buffer_2d(points_slice, r_tris, r_tris_size, arena, heap);
        }
      }
    }
  }
};

extern "C" {

DLL_EXPORT void UniV_extract_data_padding2d(UMesh *umesh,
                                            const float pad,
                                            float2 *tris,
                                            int &r_tris_size,
                                            float2 *r_lines,
                                            int &r_lines_size)
{
  assert(r_tris_size == 0);
  assert(r_lines_size == 0);

  Padding2D::extract_data_padding_2d(umesh, pad, tris, r_tris_size, r_lines, r_lines_size);

  int total_tris = poly_to_tri_count(umesh->bm->totface, umesh->bm->totloop);

  /*Each triangle can have 3 lines, the same number of connecting lines, and each line
   * requires 2 points.*/
  int max_lines = ((total_tris * 3)     /* Max triangle lines. */
                   + (total_tris * 3)); /* Max filler lines*/
  max_lines *= 2;                       /*Line points.*/

  /* Each triangle can have 6 triangles, as well as 3 triangles to fill in,
   * and each triangle requires 3 points.
   */
  int max_tris = ((total_tris * 6)     /* Max tris for tris.*/
                  + (total_tris * 3)); /* Max filler tris.*/
  max_tris *= 3;                       /* Max paints for tris.*/

  /*
   * Sometimes, on non-manifold edges with different face flips, more lines (and possibly
   * triangles) are needed, but this is a very extreme case that, in theory, should never occur
   * when using isects. Still, it`s worth keeping in mind.
   */
  max_lines *= 2;
  max_tris *= 2;

  bool is_invalid_tris_size = (r_tris_size) > max_tris;
  bool is_invalid_lines_size = (r_lines_size) > max_lines;

  if (is_invalid_tris_size || is_invalid_lines_size) [[unlikely]] {
    if (is_invalid_tris_size) {
      std::cout << "UniV: Padding Overlay: More then `" << max_tris << "` points for tris given: `"
                << r_tris_size << "`.\n";
    }
    else {
      std::cout << "UniV: Padding Overlay: More then `" << max_lines
                << "` points for lines given: `" << r_lines_size << "`.\n";
    }
    std::cout << "This error may cause the program to crash. Please make sure you are using the "
                 "latest version of the add-on, and if the error persists, please submit a bug "
                 "report with a sample file containing the minimum necessary data.\n\n";
  }
}
}
