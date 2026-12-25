/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "BLI_heap.hh"
#include "BLI_math_geom.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"
#include "BLI_polyfill_2d_beautify.hh"

#include "BLI_math_vector.hh"
#include "bbox.hh"
#include "segment.hh"
#include "umath.hh"
#include "umesh.hh"

#include <assert.h>
#include <generator>
#include <numeric>
#include <ranges>

const float ANGLE_EPS = float(math::AngleRadian::from_degree(0.5f));
const float AREA_EPS = 0.00001;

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

  float angle(AdvLine *other);
  float angle_signed(AdvLine *other);
  void update_vec();
  float length();
  void bna(float2 &pt);
  void update_reducible_angle_status();

  bool isect_with_prolongation(AdvLine *other,
                               float offset,
                               float *r_isect,
                               const float multiplayer);

  bool isect_with_first_prolongation(AdvLine *other,
                                     float offset,
                                     float *r_isect,
                                     const float multiplayer);
  bool isect_with_second_prolongation(AdvLine *other,
                                      float offset,
                                      float *r_isect,
                                      const float multiplayer);
  bool isect(AdvLine *other, float offset, float *r_isect, const float multiplayer);

  void collapse_to_next();
  void collapse_to_next_simple();
  void collapse_to_prev();
  void collapse_to_next_with_bna(float2 co);

  void reduce_by_angle_until_break();

  int size();
  std::generator<AdvLine *> lines_iter();

  bool size_less_then(const int size);
  void offset_line_with_prolongation(float offset);
  bool point_is_left(float2 c);
};

inline float AdvLine::angle(AdvLine *other)
{
  return univ::angle(this->vec, other->vec);
}

__forceinline float AdvLine::angle_signed(AdvLine *other)
{
  return univ::angle_signed(this->vec, other->vec);
}

inline void AdvLine::update_vec()
{
  this->vec = math::normalize(this->b - this->a);
}
inline float AdvLine::length()
{
  return len_v2v2(this->a, this->b);
}

inline void AdvLine::bna(float2 &pt)
{
  this->b = pt;
  this->next->a = pt;
}

_forceinline void calc_reducible_angle(AdvLine *line)
{
  line->is_reducible_angle = line->angle_signed(line->next) > 0.0f;
}
inline void AdvLine::update_reducible_angle_status()
{
  if (this == this->next) {
    this->is_reducible_angle = false;
  }
  return;

  calc_reducible_angle(this);
  calc_reducible_angle(this->next);
  calc_reducible_angle(this->prev);
}

inline bool AdvLine::isect_with_prolongation(AdvLine *other,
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

inline bool AdvLine::isect_with_first_prolongation(AdvLine *other,
                                                   float offset,
                                                   float *r_isect,
                                                   const float multiplayer = 2.0f)
{
  offset *= multiplayer;
  return isect_seg_seg_v2_point(
             this->a, this->b + (this->vec * offset), other->a, other->b, r_isect) == 1;
}

inline bool AdvLine::isect_with_second_prolongation(AdvLine *other,
                                                    float offset,
                                                    float *r_isect,
                                                    const float multiplayer = 2.0f)
{
  offset *= multiplayer;
  return isect_seg_seg_v2_point(
             this->a, this->b, other->a - (other->vec * offset), other->b, r_isect) == 1;
}

inline bool AdvLine::isect(AdvLine *other,
                           float offset,
                           float *r_isect,
                           const float multiplayer = 2.0f)
{
  offset *= multiplayer;
  return isect_seg_seg_v2_point(this->a, this->b, other->a, other->b, r_isect) == 1;
}

inline void AdvLine::collapse_to_next()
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

inline void AdvLine::collapse_to_next_simple()
{
  AdvLine *nxt = this->next;
  assert(this != nxt);
  this->b = nxt->b;

  this->next = nxt->next;
  this->next->prev = this;

  nxt->next = nullptr;
  nxt->prev = nullptr;
}

inline void AdvLine::collapse_to_prev()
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

inline void AdvLine::collapse_to_next_with_bna(float2 co)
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

inline int AdvLine::size()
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
inline std::generator<AdvLine *> AdvLine::lines_iter()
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

inline void AdvLine::reduce_by_angle_until_break()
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

__forceinline bool AdvLine::size_less_then(const int size)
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

inline void AdvLine::offset_line_with_prolongation(float offset)
{
  this->update_vec();
  float2 n = math::orthogonal(this->vec);
  n *= offset;

  this->a += n;
  this->b += n;

  this->a += vec * offset;
  this->b -= vec * offset;
}

inline bool AdvLine::point_is_left(float2 c)
{
  return math::cross(this->b - this->a, c - this->a) > 0.0f;
}

namespace Padding2D {

struct PaddingData {
  AdvLine *line;
  bool is_outer;
  bool is_flipped;
  // char _pad[2];
  float seg_signed_area_uv;
};

/* That remove co-planars, usefully for isect. */
template<typename bool use_aspect = false>
inline PaddingData get_initialized_lines_from_reduced_segment_by_angle(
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
      BMLoop *crn_next = *it;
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

    if (univ::isclose(angle, 0.0, AREA_EPS)) [[likely]] {
      float length = math::length(first_diff);
      if (!univ::isclose(length, 0.0f, AREA_EPS)) {
        circular_points[0] = circular_points.pop_last();
        if (size == 3) {
          return padding_data;
        }
      }
    }
  }
  else {
    if (size == 1) {
      assert(crn != nullptr);
      circular_points.append_unchecked(get_uv_co(crn->next, uv));
      if (circular_points[0] == circular_points[1]) {
        return padding_data;
      }
      /* For outering, for avoid incorrect size in `polyfill_beautify`. */
      face_signed_uv_area = 1.0f;
      seg_signed_uv_area = 1.0f;
      //
    }
    else if (size == 2) {
      assert(crn != nullptr);
      circular_points.append_unchecked(get_uv_co(crn->next, uv));
      if (univ::all_equal(circular_points) || (circular_points[1] == circular_points[2])) {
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
      calc_reducible_angle(&prev_line);
    }
  }
  adv_lines.last().next = &adv_lines.first();
  adv_lines.first().prev = &adv_lines.last();
  calc_reducible_angle(&adv_lines.last());

  return PaddingData{.line = &adv_lines.first(),
                     .is_outer = is_outer,
                     .is_flipped = island_is_flipped,
                     .seg_signed_area_uv = seg_signed_uv_area};
}

inline AdvLine *final_clip_from_offset_lines(AdvLine *lead_line,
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
      has_potential_self_isect = false;
    }
  }
  return lead_line;
  if ((!has_potential_self_isect) || (univ::isclose(seg_signed_area_uv, 0.0f, AREA_EPS))) {
    return lead_line;
  }
}

inline void polyfill_add_to_buffer_2d(
    Vector<float2> &projverts, float2 *r_tris, int &r_tris_size, MemArena *arena, Heap *heap)
{
  assert(circular_points.size() >= 3);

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

inline void fill_lines_and_tris_from_segment(AdvLine *line,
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
    r_lines[r_lines_size++] = circular_points[l->idx];
    r_lines[r_lines_size++] = circular_points[l->next->idx];

    r_lines[r_lines_size++] = a;
    r_lines[r_lines_size++] = b;

    /* Non-linked case.*/
    c = l->next->a;
    if (b != c) [[unlikely]] {
      r_lines[r_lines_size++] = b;
      r_lines[r_lines_size++] = c;

      r_tris[r_tris_size++] = b;
      r_tris[r_tris_size++] = circular_points[l->next->idx];
      r_tris[r_tris_size++] = c;
    }

    if (l->idx + 1 == l->next->idx) [[likely]] {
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
    else if (l->idx < l->next->idx) [[likely]] {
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

inline bool extract_data_padding_2d(
    UMesh *umesh, float pad, float2 *r_tris, int &r_tris_size, float2 *r_lines, int &r_lines_size)
{
  if (umesh->aspect > 1.0) {
    pad *= umesh->aspect;
  }

  MemArena *arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, "param polyfill arena");
  Heap *heap = BLI_heap_new_ex(BLI_POLYFILL_ALLOC_NGON_RESERVE);

  /* Buffer for original points. */
  Vector<float2> circular_points = Vector<float2>();
  circular_points.reserve(umesh->bm->totloop * 2);

  /* Buffer for lines. */
  Vector<AdvLine> adv_lines = Vector<AdvLine>();
  adv_lines.reserve(umesh->bm->totloop * 2);

  for (auto seg_it : Segments::from_all_border_corners_fast_iter(umesh)) {
    adv_lines.clear();
    circular_points.clear();
    PaddingData padding_data = Padding2D::get_initialized_lines_from_reduced_segment_by_angle(
        std::move(seg_it), umesh, circular_points, adv_lines);

    AdvLine *line = padding_data.line;
    /* Zero length or non-manifold case. */
    if (line == nullptr) {
      if (circular_points.size() != 0) {
        BBox bb;
        bb.calc_bbox(circular_points);
        bb.pad(float2(pad, pad));

        for (float2 &co : bb.get_tris_draw_data()) {
          r_tris[r_tris_size++] = co;
        }
        for (float2 &co : bb.get_lines_draw_data()) {
          r_tris[r_lines_size++] = co;
        }
      }
      continue;
    }

    // if (!univ::isclose(padding_data.seg_signed_area_uv, 0.0f, AREA_EPS)){
    //       line = cls->reduce(line, pad, padding_data.is_outer, padding_data.is_flipped, 1.6f);}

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
      l->vec = float2{1.0f, 0.0f};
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

    if (umesh->aspect != 1.0f) {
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
  if ((circular_points.size() >= 2) && (adv_lines.size() >= 2)) {
    return ((circular_points[0] == circular_points[1]) && (adv_lines[0].a == adv_lines[1].b));
  }
  return false;
}

}  // namespace Padding2D
