/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <generator>
#include <vector>

#include "bmesh.hh"
#include "umesh.hh"
#include "utils/bm_tag.hh"
#include "utils/bm_walk.hh"

namespace Segments {

template<VisibleType VT>
inline std::generator<BMLoop *> _get_all_visible_boundary_corners_iter(UMesh *umesh)
{
  const int uv = umesh->uv;
  const int sync = umesh->sync;

  UMESH_EDGES_ITER(e, umesh)
  {
    if (BM_edge_is_contiguous(e)) {
      BMLoop *crn_a = e->l;
      BMLoop *crn_b = crn_a->radial_prev;

      if (is_boundary<VT>(crn_a, uv, sync)) {
        if (is_visible<VT>(crn_a->f, sync)) {
          co_yield crn_a;
        }
        if (is_visible<VT>(crn_b->f, sync)) {
          co_yield crn_b;
        }
      }
      else {
        if (!is_visible<VT>(crn_a->f, sync)) {
          co_yield crn_b;
        }
      }
    }
    else {
      EDGE_CORNERS_ITER(crn, e)
      {
        if (is_visible<VT>(crn->f, sync)) {
          co_yield crn;
        }
      }
    }
  }
}

template<VisibleType VT>
inline std::generator<std::generator<BMLoop *>> from_all_border_corners_fast_iter(UMesh *umesh)
{
  blender::BM_mesh_elem_index_ensure(umesh->bm, BM_LOOP);
  std::vector<bool> visited(umesh->bm->totloop);

  auto lz_get_next_boundaries = [&visited, &umesh](BMLoop *next_crn) -> std::generator<BMLoop *> {
    co_yield next_crn;

    for (;;) {
      next_crn = get_linked_forward_boundary_crn_from_boundary<VT>(
          next_crn->next, umesh->uv, umesh->sync);

      if (visited[next_crn->head.index]) {
        break;
      }
      else {
        visited[next_crn->head.index] = true;
        co_yield next_crn;
      }
    }
  };

  for (BMLoop *crn : _get_all_visible_boundary_corners_iter<VT>(umesh)) {
    if (visited[crn->head.index]) {
      continue;
    }
    visited[crn->head.index] = true;
    co_yield lz_get_next_boundaries(crn);
  }
}

}  // namespace Segments
