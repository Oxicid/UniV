/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "bm_tag.hh"
#include "bmesh.hh"
#include "umesh.hh"

using namespace blender;

template<VisibleType VT>
BMLoop *get_linked_forward_boundary_crn_from_boundary(BMLoop *first_crn,
                                                      int uv,
                                                      bool sync [[maybe_unused]])
{
  BMLoop *bm_iter = first_crn;

  for (;;) {
    if (is_boundary<VT>(bm_iter, uv, sync)) {
      return bm_iter;
    }
    bm_iter = bm_iter->radial_prev->next;
    if (bm_iter == first_crn) {
      return first_crn;
    }
  }
}
