/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"
#include <algorithm>
#include <assert.h>
#include <ranges>
#include <type_traits>

using namespace blender;

namespace univ {

inline float angle(float2 &a, float2 &b)
{
  return angle_v2v2((float *)(&a), (float *)(&b));
}

inline float angle(const float3 &a, const float3 &b)
{
  return angle_v3v3((float *)(&a), (float *)(&b));
}

inline float angle_signed(float2 &a, float2 &b)
{
  return angle_signed_v2v2((float *)(&a), (float *)(&b));
}
inline float isclose(float a, float b, float abs_tol)
{
  return fabs(b - a) <= abs_tol;
}
inline bool vec_isclose(float2 a, float2 b, float abs_tol = 0.00001f)
{
  return math::is_equal(a, b, abs_tol);
}
inline bool vec_isclose(float3 a, float3 b, float abs_tol = 0.00001f)
{
  return math::is_equal(a, b, abs_tol);
}

inline bool vec_isclose_to_zero(float2 delta, float abs_tol = 0.00001f)
{
  return math::is_zero(delta, abs_tol);
}
inline bool vec_isclose_to_zero(float3 delta, float abs_tol = 0.00001f)
{
  return math::is_zero(delta, abs_tol);
}

inline bool vec_isclose_to_uniform(float2 delta, float abs_tol = 0.00001f)
{
  return math::is_equal(delta, float2(1.0f, 1.0f), abs_tol);
}
inline bool vec_isclose_to_uniform(float3 delta, float abs_tol = 0.00001f)
{
  return math::is_equal(delta, float3(1.0f, 1.0f, 1.0f), abs_tol);
}

inline bool vec_isclose_to_uniform_abs(float3 delta, float abs_tol = 0.00001f)
{
  return math::is_equal(math::abs(delta), float3(1.0f, 1.0f, 1.0f), abs_tol);
}

template<typename T>
inline bool rotate_2d(Vector<T> &points, float angle, float2 pivot, float aspect = 1.0f)
{
  if (isclose(angle, 0.0f, 0.0001f)) {
    return false;
  }
  float2x2 rot_matrix = math::from_rotation<float2x2>(angle);
  if (aspect != 1.0f) {
    rot_matrix[1][0] = rot_matrix[1][0] * aspect;
    rot_matrix[0][1] = rot_matrix[0][1] / aspect;
  }
  float2 diff = pivot - (pivot * rot_matrix);
  for (auto &pt : points) {
    if constexpr (std::is_pointer_v<T>) {
      *pt = (*pt * rot_matrix) + diff;
    }
    else {
      pt = (pt * rot_matrix) + diff;
    }
  }
  return true;
}

template<typename T> bool all_equal(const Vector<T> &values)
{
  if (values.is_empty()) {
    return true;
  }

  if constexpr (std::is_pointer_v<T>) {
    return std::ranges::all_of(values, [&](const T *elem) { return *elem == *values[0]; });
  }
  else {
    return std::ranges::all_of(values, [&](const T &elem) { return elem == values[0]; });
  }
}

template<typename T> float calc_signed_area_uv_from_points(Vector<T> &points)
{
  float area = 0.0;
  float2 first_crn_co;

  if constexpr (std::is_pointer_v<T>) {
    assert(points->size() != 0);
    first_crn_co = *points.last();
  }
  else {
    assert(points.size() != 0);
    first_crn_co = points.last();
  }

  for (auto next_crn_co : points) {
    if constexpr (std::is_pointer_v<T>) {
      area += math::cross(first_crn_co, *next_crn_co);
      first_crn_co = *next_crn_co;
    }
    else {
      area += math::cross(first_crn_co, next_crn_co);
      first_crn_co = next_crn_co;
    }
  }
  return area * 0.5;
}
}  // namespace univ
