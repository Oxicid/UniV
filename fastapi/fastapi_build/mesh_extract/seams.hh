/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "bm_tag.hh"
#include "umesh.hh"

template<VisibleType VT> int extract_data_seams2d_impl(UMesh *umesh, float2 *r_array)
{
  int total_lines = 0;
  const int uv = umesh->uv;

  UMESH_EDGES_ITER(e, umesh)
  {

    if (BM_elem_flag_test(e, BM_ELEM_SEAM)) {

      EDGE_CORNERS_ITER(crn, e)
      {
        if (is_visible<VT>(crn->f)) {
          r_array[total_lines++] = get_uv_co(crn, uv);
          r_array[total_lines++] = get_uv_co(crn->next, uv);
        }
      }
    }
  }
  return total_lines;
}
