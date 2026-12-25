/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "umesh.hh"
#include "utils/bm_tag.hh"
#include <iostream>

using namespace blender;

template<VisibleType VT> int extract_data_seams2d_impl(UMesh *umesh, float2 *r_array)
{
  int total_lines = 0;
  const int uv = umesh->uv;

  UMESH_EDGES_ITER(e, umesh)
  {

    if (BM_elem_flag_test(e, BM_ELEM_SEAM)) {

      EDGE_CORNERS_ITER(crn, e)
      {
        if (is_visible<VT>(crn->f, umesh)) {
          r_array[total_lines++] = get_uv_co(crn, uv);
          r_array[total_lines++] = get_uv_co(crn->next, uv);
        }
      }
    }
  }
  return total_lines;
}

extern "C" {

DLL_EXPORT int UniV_extract_data_seams2d(UMesh *umesh, float2 *r_array)
{
  if (umesh->uv == -1) {
    std::cout << "UniV: FastAPI: UniV_extract_data_seams2d: Can't get uv layer index\n";
    return 0;
  }

  if (umesh->is_full_face_selected()) {
    return extract_data_seams2d_impl<VisibleType::FullSelected>(umesh, r_array);
  }
  else if (umesh->sync) {
    return extract_data_seams2d_impl<VisibleType::Sync>(umesh, r_array);
  }
  else {
    return extract_data_seams2d_impl<VisibleType::NonSync>(umesh, r_array);
  }
}
}
