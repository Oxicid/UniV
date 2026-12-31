/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "BLI_heap.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"
#include "BLI_polyfill_2d_beautify.hh"

#include "umesh.hh"
#include <BLI_array.hh>
#include <BLI_math_geom_c.hh>
#include <BLI_math_vector_types.hh>
#include <BLI_sys_types.hh>
#include <bmesh_class.hh>
#include <cassert>
#include <iostream>
#include <utils/bm_tag.hh>
#include <uversion.hh>

inline static void polyfill_add_to_buffer_3d(
    BMFace *f, float3 *r_tris, int &r_tris_size, MemArena *arena, Heap *heap)
{
  switch (f->len) {
    case 3: {
      /* `0 1 2` -> `0 1 2` */
      BMLoop *crn = BM_FACE_FIRST_LOOP(f);
      r_tris[r_tris_size++] = crn->v->co;
      r_tris[r_tris_size++] = crn->next->v->co;
      r_tris[r_tris_size++] = crn->prev->v->co;
      break;
    }
    case 4: {
      /* `0 1 2 3` -> (`0 1 2`, `0 2 3`) */
      BMLoop *l_ptr_a_0 = BM_FACE_FIRST_LOOP(f);
      BMLoop *l_ptr_b_0 = l_ptr_a_0;
      BMLoop *l_ptr_a_1 = l_ptr_b_0->next;

      BMLoop *l_ptr_a_2 = l_ptr_a_1->next;
      BMLoop *l_ptr_b_1 = l_ptr_a_2;
      BMLoop *l_ptr_b_2 = l_ptr_b_1->next;

      if (is_quad_flip_v3_first_third_fast(
              l_ptr_a_0->v->co, l_ptr_a_1->v->co, l_ptr_a_2->v->co, l_ptr_b_2->v->co)) [[unlikely]]
      {
        /* Flip out of degenerate 0-2 state. */
        l_ptr_a_2 = l_ptr_b_2;
        l_ptr_b_0 = l_ptr_a_1;
      }

      r_tris[r_tris_size++] = l_ptr_a_0->v->co;
      r_tris[r_tris_size++] = l_ptr_a_1->v->co;
      r_tris[r_tris_size++] = l_ptr_a_2->v->co;

      r_tris[r_tris_size++] = l_ptr_b_0->v->co;
      r_tris[r_tris_size++] = l_ptr_b_1->v->co;
      r_tris[r_tris_size++] = l_ptr_b_2->v->co;

      break;
    }
    default: {

      Array<float3, BM_DEFAULT_NGON_STACK_SIZE> non_projverts(f->len);
      Array<float2, BM_DEFAULT_NGON_STACK_SIZE> projverts(f->len);

      float axis_mat[3][3];
      axis_dominant_v3_to_m3_negate(axis_mat, f->no);

      int i = 0;
      for (BMLoop *crn_iter = BM_FACE_FIRST_LOOP(f); i < f->len; crn_iter = crn_iter->next) {
        non_projverts[i] = crn_iter->v->co;
        mul_v2_m3v3(projverts[i], axis_mat, crn_iter->v->co);
        i++;
      }

      uint nfilltri = f->len - 2;
      uint(*tris)[3] = static_cast<uint(*)[3]>(
          BLI_memarena_alloc(arena, sizeof(*tris) * size_t(nfilltri)));

      BLI_polyfill_calc_arena(
          reinterpret_cast<float (*)[2]>(projverts.data()), f->len, 1, tris, arena);
      for (int j = 0; j < nfilltri; j++) {
        uint *tri = tris[j];

        r_tris[r_tris_size++] = non_projverts[tri[0]];
        r_tris[r_tris_size++] = non_projverts[tri[1]];
        r_tris[r_tris_size++] = non_projverts[tri[2]];
      }

      BLI_memarena_clear(arena);
    }
  }
}
extern "C" {

DLL_EXPORT void UniV_extract_data_non_sync_selected_3d(UMesh *umesh,
                                                       float3 *r_points,
                                                       int &r_points_size,
                                                       float3 *r_lines,
                                                       int &r_lines_size,
                                                       float3 *r_tris,
                                                       int &r_tris_size)
{
  assert(!umesh->sync);
  if (umesh->sync) {
    std::cout << "UniV: FastAPI: UniV_extract_data_flipped2d: Gen sync mode, instead non-sync.\n";
    return;
  }

  if (!USE_GENERIC_UV_SYNC) {
    assert(umesh->uv_vert_select >= 0);
    if (umesh->uv_vert_select <= -1) [[unlikely]] {
      return;
    }

    if (USE_LEGACY_NONSYNC) [[unlikely]] {
      assert(umesh->uv_edge_select >= 0);
      if (umesh->uv_edge_select <= -1) [[unlikely]] {
        return;
      }
    }
  }

  auto non_sync_sel_impl = [&]<VisibleType VT, SelectType ST, BMElemMode EM>() {
    MemArena *arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, "param polyfill arena");
    Heap *heap = BLI_heap_new_ex(BLI_POLYFILL_ALLOC_NGON_RESERVE);

    UMESH_FACES_ITER(f, umesh)
    {
      if (!is_visible<VT>(f, umesh)) {
        continue;
      }
      if (is_face_selected<VT, ST>(f, umesh)) {
        polyfill_add_to_buffer_3d(f, r_tris, r_tris_size, arena, heap);

        FACE_CORNERS_ITER(crn, f)
        {
          BMFace *pair_face = crn->radial_prev->f;
          if (!is_face_selected_simple(pair_face, umesh)) {
            if (is_visible<VT>(pair_face, umesh)) {
              r_lines[r_lines_size++] = crn->v->co;
              r_lines[r_lines_size++] = crn->next->v->co;
            }
          }
        }
      }
      else {
        if constexpr (EM == BMElemMode::Face) {
          continue;
        }

        FACE_CORNERS_ITER(crn, f)
        {
          if constexpr (EM == BMElemMode::Vert) {
            if (is_vert_selected_simple<ST>(crn, umesh)) {
              float3 co = crn->v->co;
              r_points[r_points_size++] = co;

              if (is_edge_selected_simple<ST>(crn, umesh)) {
                r_lines[r_lines_size++] = co;
                r_lines[r_lines_size++] = crn->next->v->co;
              };
            }
          }
          else {
            if (is_edge_selected_simple<ST>(crn, umesh)) {
              r_lines[r_lines_size++] = crn->v->co;
              r_lines[r_lines_size++] = crn->next->v->co;
            }
          }
        }
      }
    }

    BLI_memarena_free(arena);
    arena = nullptr;
    BLI_heap_free(heap, nullptr);
    heap = nullptr;
  };

  auto non_sync_sel_impl_split = [&]<BMElemMode EM>() {
    using enum VisibleType;
    if (USE_GENERIC_UV_SYNC) {
      if (umesh->is_full_face_selected()) {
        non_sync_sel_impl.template operator()<FullSelected, SelectType::NonSync, EM>();
      }
      else {
        non_sync_sel_impl.template operator()<NonSync, SelectType::NonSync, EM>();
      }
    }
    else {
      if (umesh->is_full_face_selected()) {
        non_sync_sel_impl.template operator()<FullSelected, SelectType::NonSyncLegacy, EM>();
      }
      else {
        non_sync_sel_impl.template operator()<NonSync, SelectType::NonSyncLegacy, EM>();
      }
    }
  };

  if (umesh->elem_mode == BMElemMode::Vert) {
    non_sync_sel_impl_split.template operator()<BMElemMode::Vert>();
  }
  else if (umesh->elem_mode == BMElemMode::Edge) {
    non_sync_sel_impl_split.template operator()<BMElemMode::Edge>();
  }
  else {
    non_sync_sel_impl_split.template operator()<BMElemMode::Face>();
  }
}
}
