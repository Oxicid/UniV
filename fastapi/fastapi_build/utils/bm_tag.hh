/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "umesh.hh"
#include <utility>

enum class VisibleType {
  Sync = 1,
  NonSync,
  FullSelected,
};

struct IsBoundaryArgs {
  bool with_seam = true;
  bool flipped_as_bound = true;
  bool invisible_check = true;
};

template<VisibleType VT> __forceinline bool is_visible(BMFace *f)
{
  switch (VT) {
    case VisibleType::Sync:
      return !BM_elem_flag_test(f, BM_ELEM_HIDDEN);
    case VisibleType::NonSync:
      return BM_elem_flag_test(f, BM_ELEM_SELECT);
    case VisibleType::FullSelected:
      return true;
    default:
      std::unreachable();
  }
}

__forceinline bool is_visible(BMFace *f, bool sync)
{
  return sync ? is_visible<VisibleType::Sync>(f) : is_visible<VisibleType::NonSync>(f);
}

template<VisibleType VT, IsBoundaryArgs args = IsBoundaryArgs{}>
__forceinline bool is_boundary(const BMLoop *crn, int uv)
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
    if (!is_visible<VT>(pair_crn->f)) {
      return true;
    }
  }

  return (get_uv_co(crn, uv) != get_uv_co(pair_crn->next, uv) ||
          get_uv_co(crn->next, uv) != get_uv_co(pair_crn, uv));
}

template<bool with_seam = true, bool flipped_as_bound = true, bool invisible_check = true>
__forceinline bool is_boundary(const BMLoop *crn, int uv, bool sync)
{
  if constexpr (invisible_check) {
    if (sync) {
      return is_boundary<VisibleType::Sync, IsBoundaryArgs{with_seam, flipped_as_bound}>(crn, uv);
    }
    else {
      return is_boundary<VisibleType::NonSync, IsBoundaryArgs{with_seam, flipped_as_bound}>(crn,
                                                                                            uv);
    }
  }
  else {
    return is_boundary<VisibleType::FullSelected,
                       IsBoundaryArgs{with_seam, flipped_as_bound, invisible_check}>(crn, uv);
  }
}
