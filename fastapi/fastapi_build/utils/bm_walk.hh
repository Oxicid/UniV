/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "bm_tag.hh"
#include "umesh.hh"

template<VisibleType VT>
BMLoop *get_linked_forward_boundary_crn_from_boundary(BMLoop *first_crn, int uv)
{
  BMLoop *bm_iter = first_crn;

  for (;;) {
    if (is_boundary<VT>(bm_iter, uv)) {
      return bm_iter;
    }
    bm_iter = bm_iter->radial_prev->next;
    if (bm_iter == first_crn) {
      return first_crn;
    }
  }
}
