/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "BLI_vector.hh"
#include <BLI_math_vector_types.hh>
#include <bmesh_class.hh>
#include <cmath>
#include <intern/math_vector_inline.cc>

using namespace blender;

enum class ScaleType { Anisotropic = 1, Uniform, Scaled };

template<bool normalized = true> inline float calc_area_uv_signed(const Vector<float2> &coords)
{
  float area = 0.0;

  float2 prev_uv_co = coords.last();
  for (float2 curr_co : coords) {
    area += math::cross(prev_uv_co, curr_co);
    prev_uv_co = curr_co;
  }
  if constexpr (normalized) {
    return area;
  }
  else {
    return area * 0.5;
  }
}

template<bool normalized = true> inline float calc_face_area_uv(const Vector<float2> &coords)
{
  return abs(calc_area_uv_signed<normalized>(coords));
}

template<ScaleType ScaleT = ScaleType::Anisotropic, bool normalized = true>
inline float calc_face_area_3d(BMFace *f, [[maybe_unused]] const float3 scale)
{
  const BMLoop *l_iter, *l_first;
  l_iter = l_first = BM_FACE_FIRST_LOOP(f);

  float n[3];
  zero_v3(n);

  float3 co_prev = l_iter->v->co;
  if constexpr (ScaleT == ScaleType::Anisotropic)
    co_prev *= scale;

  do {
    float3 co_curr = l_iter->next->v->co;
    if constexpr (ScaleT == ScaleType::Anisotropic) {
      co_curr *= scale;
    }

    add_newell_cross_v3_v3v3(n, co_prev, co_curr);
    co_prev = co_curr;
  } while ((l_iter = l_iter->next) != l_first);

  float area;
  if constexpr (normalized) {
    area = len_v3(n) * 0.5f;
  }
  else {
    area = len_v3(n);
  }

  if constexpr (ScaleT == ScaleType::Scaled) {
    return area * pow(scale.z, 2.0f);
  }
  else {
    return area;
  }
}
