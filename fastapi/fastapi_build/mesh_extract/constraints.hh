/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "bm_tag.hh"
#include "umesh.hh"

#define DIAGONAL_CONSTR 1
#define VERTICAL_CONSTR 2
#define HORIZONTAL_CONSTR 3

template<VisibleType VT>
void extract_data_constraints2d_impl(UMesh *umesh,
                                     const int constr_offset,
                                     float2 *r_array_hv,
                                     float2 *r_array_d,
                                     int *r_tot_v,
                                     int *r_tot_h,
                                     int *r_tot_d)
{
  int total_vlines = 0;
  int inv_total_hlines = (umesh->bm->totloop * 2);
  int total_dlines = 0;

  const int uv = umesh->uv;

  UMESH_EDGES_ITER(e, umesh)
  {

    void *value = POINTER_OFFSET(e->head.data, constr_offset);

    int edge_idx = *(int *)value;

    if (edge_idx) {
      EDGE_CORNERS_ITER(crn, e)
      {

        if (is_visible<VT>(crn->f)) [[likely]] {
          int bits = edge_idx & 3;

          if (bits == VERTICAL_CONSTR) {
            r_array_hv[total_vlines++] = get_uv_co(crn, uv);
            r_array_hv[total_vlines++] = get_uv_co(crn->next, uv);
          }
          else if (bits == HORIZONTAL_CONSTR) {
            r_array_hv[--inv_total_hlines] = get_uv_co(crn->next, uv);
            r_array_hv[--inv_total_hlines] = get_uv_co(crn, uv);
          }
          else if (bits == DIAGONAL_CONSTR) {
            r_array_d[total_dlines++] = get_uv_co(crn, uv);
            r_array_d[total_dlines++] = get_uv_co(crn->next, uv);
          }
        }
        edge_idx >>= 2;
      }
    }

    *r_tot_v = total_vlines;
    *r_tot_h = (umesh->bm->totloop * 2) - inv_total_hlines;
    *r_tot_d = total_dlines;
  }
}
