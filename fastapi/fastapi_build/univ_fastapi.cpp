/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <assert.h>
#include <generator>
#include <iostream>

#include "BLI_math_matrix.hh"
#include "bm_tag.hh"
#include "constraints.hh"
#include "flips.hh"
#include "padding.hh"
#include "seams.hh"
#include "segment.hh"
#include "umath.hh"

using namespace blender;

/* This counter should only be changed when new features are added or critical changes are made. */
#define FASTAPI_VERSION 7

#ifdef _WIN32
#  define DLL_EXPORT __declspec(dllexport)
#else
#  define DLL_EXPORT
#endif

extern "C" {
DLL_EXPORT int version()
{
  return FASTAPI_VERSION;
}

DLL_EXPORT void UniV_extract_data_constraints2d(UMesh *umesh,
                                                const int constr_offset,
                                                float2 *r_array_hv,
                                                float2 *r_array_d,
                                                int *r_tot_v,
                                                int *r_tot_h,
                                                int *r_tot_d)
{
  if (umesh->uv == -1) {
    std::cout << "UniV: FastAPI: UniV_extract_data_constraints2d: Can't get uv layer index\n";
    return;
  }

  if (umesh->is_full_face_selected()) {
    extract_data_constraints2d_impl<VisibleType::FullSelected>(
        umesh, constr_offset, r_array_hv, r_array_d, r_tot_v, r_tot_h, r_tot_d);
  }
  else if (umesh->sync) {
    extract_data_constraints2d_impl<VisibleType::Sync>(
        umesh, constr_offset, r_array_hv, r_array_d, r_tot_v, r_tot_h, r_tot_d);
  }
  else {
    extract_data_constraints2d_impl<VisibleType::NonSync>(
        umesh, constr_offset, r_array_hv, r_array_d, r_tot_v, r_tot_h, r_tot_d);
  }
}

DLL_EXPORT int UniV_extract_data_flipped2d(UMesh *umesh, float2 *r_array)
{

  if (umesh->uv == -1) {
    std::cout << "UniV: FastAPI: UniV_extract_data_flipped2d: Can't get uv layer index\n";
    return 0;
  }

  if (umesh->is_full_face_selected()) {
    return extract_data_flipped2d_impl<VisibleType::FullSelected>(umesh, r_array);
  }
  else if (umesh->sync) {
    return extract_data_flipped2d_impl<VisibleType::Sync>(umesh, r_array);
  }
  else {
    return extract_data_flipped2d_impl<VisibleType::NonSync>(umesh, r_array);
  }
}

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

DLL_EXPORT void UniV_extract_data_padding2d(UMesh *umesh,
                                            const float pad,
                                            float2 *tris,
                                            int &r_tris_size,
                                            float2 *r_lines,
                                            int &r_lines_size)
{
  assert(r_tris_size == 0);
  assert(r_lines_size == 0);

  Padding2D::extract_data_padding_2d(umesh, pad, tris, r_tris_size, r_lines, r_lines_size);

  int total_tris = poly_to_tri_count(umesh->bm->totface, umesh->bm->totloop);

  /*Each triangle can have 3 lines, the same number of connecting lines, and each line
   * requires 2 points.*/
  int max_lines = ((total_tris * 3)     /* Max triangle lines. */
                   + (total_tris * 3)); /* Max filler lines*/
  max_lines *= 2;                       /*Line points.*/

  /* Each triangle can have 6 triangles, as well as 3 triangles to fill in,
   * and each triangle requires 3 points.
   */
  int max_tris = ((total_tris * 6)     /* Max tris for tris.*/
                  + (total_tris * 3)); /* Max filler tris.*/
  max_tris *= 3;                       /* Max paints for tris.*/

  /*
   * Sometimes, on non-manifold edges with different face flips, more lines (and possibly
   * triangles) are needed, but this is a very extreme case that, in theory, should never occur
   * when using isects. Still, it`s worth keeping in mind.
   */
  max_lines *= 2;
  max_tris *= 2;

  bool is_invalid_tris_size = (r_tris_size) > max_tris;
  bool is_invalid_lines_size = (r_lines_size) > max_lines;

  if (is_invalid_tris_size || is_invalid_lines_size) [[unlikely]] {
    if (is_invalid_tris_size) {
      std::cout << "UniV: Padding Overlay: More then `" << max_tris << "` points for tris given: `"
                << r_tris_size << "`.\n";
    }
    else {
      std::cout << "UniV: Padding Overlay: More then `" << max_lines
                << "` points for lines given: `" << r_lines_size << "`.\n";
    }
    std::cout << "This error may cause the program to crash. Please make sure you are using the "
                 "latest version of the add-on, and if the error persists, please submit a bug "
                 "report with a sample file containing the minimum necessary data.\n\n";
  }
}

// DLL_EXPORT void UniV_calc_tessellation_for_face_impl(std::array<BMLoop *, 3> *looptris,
//                                                       BMFace *efa,
//                                                       MemArena **pf_arena_p,
//                                                       const bool face_normal)
//
//{
//	UniV_calc_tessellation_for_face_impl(looptris, efa, pf_arena_p, false);
//
// }
//
// DLL_EXPORT void UniV_polyfill_calc(const float (*coords)[2],
//                        unsigned int coords_num,
//                        int coords_sign,
//                        unsigned int (*r_tris)[3]) {
//     BLI_polyfill_calc(coords, coords_num, 1, r_tris);
// }
}
