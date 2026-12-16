/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "bmesh.hh"

using namespace blender;

enum class VisibleType {
  RuntimeCheck = 1,
  Sync,
  NonSync,
  FullSelected,
};

enum class SelectType {
  RuntimeCheck = 1,
  ValidSync,
  InvalidSync,
  NonSync,
  NonSyncLegacy,
};

struct IsBoundaryArgs {
  bool with_seam = true;
  bool flipped_as_bound = true;
  bool invisible_check = true;
};

inline float2 &get_uv_co(const BMLoop *l, int uv)
{
  float *data = BM_ELEM_CD_GET_FLOAT_P(l, uv);
  return *reinterpret_cast<float2 *>(data);
}

template<VisibleType VT = VisibleType::RuntimeCheck>
inline bool is_visible(BMFace *f, bool sync [[maybe_unused]])
{
  switch (VT) {
    case VisibleType::Sync:
      return !BM_elem_flag_test(f, BM_ELEM_HIDDEN);
    case VisibleType::NonSync:
      return BM_elem_flag_test(f, BM_ELEM_SELECT);
    case VisibleType::FullSelected:
      return true;
    case VisibleType::RuntimeCheck:
      if (sync) {
        return !BM_elem_flag_test(f, BM_ELEM_HIDDEN);
      }
      return BM_elem_flag_test(f, BM_ELEM_SELECT);
    default:
      std::unreachable();
  }
}

template<VisibleType VT = VisibleType::RuntimeCheck, IsBoundaryArgs args = IsBoundaryArgs{}>
inline bool is_boundary(const BMLoop *crn, const int uv, bool sync [[maybe_unused]])
{
  BMLoop *pair_crn = crn->radial_prev;
  if (crn == pair_crn) {
    return true;
  }
  if constexpr (args.with_seam) {
    if (BM_elem_flag_test(crn->e, BM_ELEM_SEAM)) {
      return true;
    }
  }
  if constexpr (args.flipped_as_bound) {
    if (crn->v == pair_crn->v) {
      return true;
    }
  }
  if constexpr (args.invisible_check) {
    if (!is_visible<VT>(pair_crn->f, sync)) {
      return true;
    }
  }
  return (get_uv_co(crn, uv) != get_uv_co(pair_crn->next, uv) ||
          get_uv_co(crn->next, uv) != get_uv_co(pair_crn, uv));
}
