/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "BLI_heap.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"
#include "BLI_polyfill_2d_beautify.hh"
#include "BLI_vector.hh"
#include "umesh.hh"

#include "utils/umath.hh"

#include "utils/ubm.hh"
#include <BLI_math_vector.hh>
#include <BLI_math_vector_types.hh>
#include <BLI_sys_types.hh>
#include <bmesh_class.hh>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <iostream>
#include <utils/bm_tag.hh>

inline static void polyfill_indices_to_buffer_3d(Vector<float2> &coords,
                                                 int *r_tris_idx,
                                                 int &r_tris_idx_size,
                                                 int &idx_offset,
                                                 MemArena *arena,
                                                 Heap *heap)
{
  switch (coords.size()) {
    case 3: {
      /* `0 1 2` -> `0 1 2` */
      r_tris_idx[r_tris_idx_size++] = idx_offset;
      r_tris_idx[r_tris_idx_size++] = idx_offset + 1;
      r_tris_idx[r_tris_idx_size++] = idx_offset + 2;
      idx_offset += 3;
      break;
    }
    [[likely]] case 4: {
      /* `0 1 2 3` -> (`0 1 2`, `0 2 3`) */

      r_tris_idx[r_tris_idx_size++] = idx_offset;
      r_tris_idx[r_tris_idx_size++] = idx_offset + 1;
      r_tris_idx[r_tris_idx_size++] = idx_offset + 2;

      r_tris_idx[r_tris_idx_size++] = idx_offset;
      r_tris_idx[r_tris_idx_size++] = idx_offset + 2;
      r_tris_idx[r_tris_idx_size++] = idx_offset + 3;
      idx_offset += 4;
      break;
    }
    default: {

      uint nfilltri = coords.size() - 2;
      uint(*tris)[3] = static_cast<uint(*)[3]>(
          BLI_memarena_alloc(arena, sizeof(*tris) * size_t(nfilltri)));

      BLI_polyfill_calc_arena(
          reinterpret_cast<float (*)[2]>(coords.data()), coords.size(), 1, tris, arena);
      for (int j = 0; j < nfilltri; j++) {
        uint *tri = tris[j];

        r_tris_idx[r_tris_idx_size++] = tri[0] + idx_offset;
        r_tris_idx[r_tris_idx_size++] = tri[1] + idx_offset;
        r_tris_idx[r_tris_idx_size++] = tri[2] + idx_offset;
      }

      idx_offset += coords.size();
      BLI_memarena_clear(arena);
    }
  }
}

extern "C" {

DLL_EXPORT int UniV_extract_data_stretch_area_2d(UMesh *umesh,
                                                 float2 *r_points,
                                                 float *r_area_ratio,
                                                 int *r_idx,
                                                 int &r_idx_size,
                                                 float &r_total_area_uv,
                                                 float &r_total_area_3d,
                                                 float3 input_scale)
{
  assert(umesh != nullptr);
  assert(r_total_area_uv == 0.0f);
  assert(r_total_area_3d == 0.0f);
  const int uv = umesh->uv;
  int r_points_size = 0;

  if (uv == -1) {
    std::cout << "UniV: FastAPI: UniV_extract_data_flipped2d: Can't get uv layer index.\n";
    return r_points_size;
  }

  const float3 scale = math::abs(input_scale);

  auto stretch_area_impl = [&]<VisibleType VT, ScaleType ScT>() {
    MemArena *arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, "param polyfill arena");
    Heap *heap = BLI_heap_new_ex(BLI_POLYFILL_ALLOC_NGON_RESERVE);

    int idx_offset = 0;
    int ratio_size = 0;
    Vector<float2> coords_uv;

    UMESH_FACES_ITER(f, umesh)
    {
      if (!is_visible<VT>(f, umesh)) {
        continue;
      }
      coords_uv.reserve(f->len);
      FACE_CORNERS_ITER(crn, f)
      {
        float2 uv_co = get_uv_co(crn, uv);
        r_points[r_points_size++] = uv_co;
        coords_uv.append_unchecked(uv_co);
      }

      polyfill_indices_to_buffer_3d(coords_uv, r_idx, r_idx_size, idx_offset, arena, heap);

      float area_uv = calc_face_area_uv<false>(coords_uv);
      coords_uv.clear();
      float area_3d = calc_face_area_3d<ScT, false>(f, scale);

      r_total_area_uv += area_uv;
      r_total_area_3d += area_3d;

      float aspect_ratio = 0.0;
      if (area_uv > FLT_EPSILON and area_3d > FLT_EPSILON) [[likely]] {
        aspect_ratio = area_uv / area_3d;
      }

      for (int expected = ratio_size + f->len; ratio_size < expected; ratio_size++) {
        r_area_ratio[ratio_size] = aspect_ratio;
      }
    }

    r_idx_size /= 3;

    BLI_memarena_free(arena);
    arena = nullptr;
    BLI_heap_free(heap, nullptr);
    heap = nullptr;
  };

  auto stretch_area_impl_split = [&]<ScaleType ScT>() {
    if (umesh->is_full_face_selected()) {
      stretch_area_impl.template operator()<VisibleType::FullSelected, ScT>();
    }
    else if (umesh->sync) {
      stretch_area_impl.template operator()<VisibleType::Sync, ScT>();
    }
    else {
      stretch_area_impl.template operator()<VisibleType::NonSync, ScT>();
    }
  };

  if (univ::vec_isclose_to_uniform_abs(scale)) {
    stretch_area_impl_split.template operator()<ScaleType::Uniform>();
  }
  else if (univ::vec_isclose(scale, scale.zzz())) {
    stretch_area_impl_split.template operator()<ScaleType::Scaled>();
  }
  else {
    stretch_area_impl_split.template operator()<ScaleType::Anisotropic>();
  }
  return r_points_size;
}

DLL_EXPORT int UniV_extract_data_stretch_angle_2d(UMesh *umesh,
                                                  float2 *r_points,
                                                  float *r_angles_uv,
                                                  float *r_angles_3d,

                                                  int *r_idx,
                                                  int &r_idx_size,
                                                  float3 input_scale)
{
  assert(umesh != nullptr);

  const int uv = umesh->uv;
  int r_points_size = 0;
  if (uv == -1) {
    std::cout << "UniV: FastAPI: UniV_extract_data_flipped2d: Can't get uv layer index.\n";
    return r_points_size;
  }

  const float3 scale = math::abs(input_scale);

  auto stretch_area_impl = [&]<VisibleType VT, ScaleType ScT>() {
    MemArena *arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, "param polyfill arena");
    Heap *heap = BLI_heap_new_ex(BLI_POLYFILL_ALLOC_NGON_RESERVE);

    int idx_offset = 0;
    int ratio_size = 0;
    Vector<float2> coords_uv;

    UMESH_FACES_ITER(f, umesh)
    {
      if (!is_visible<VT>(f, umesh)) {
        continue;
      }
      coords_uv.reserve(f->len);

      BMLoop *prev_crn = BM_FACE_FIRST_LOOP(f)->prev;

      /* Store last vectors, for 10 % speedup for quads(for tris better). */
      float2 last_uv_co = get_uv_co(prev_crn, uv);
      float2 last_uv_vec = (last_uv_co - get_uv_co(prev_crn->next, uv));

      float3 last_3d_vec = (static_cast<float3>(prev_crn->v->co) -
                            static_cast<float3>(prev_crn->next->v->co));
      if constexpr (ScT == ScaleType::Anisotropic) {
        last_3d_vec *= scale;
      }
      last_3d_vec = math::normalize(last_3d_vec);

      float2 prev_uv_vec = last_uv_vec;
      float3 prev_3d_vec = last_3d_vec;

      float2 curr_uv_vec;
      float3 curr_3d_vec;
      FACE_CORNERS_ITER(crn, f)
      {
        if (crn != prev_crn) {
          float2 uv_co = get_uv_co(crn, uv);
          coords_uv.append_unchecked(uv_co);
          r_points[r_points_size] = uv_co;

          curr_uv_vec = (uv_co - get_uv_co(crn->next, uv));
          curr_3d_vec = (static_cast<float3>(crn->v->co) - static_cast<float3>(crn->next->v->co));

          if constexpr (ScT == ScaleType::Anisotropic) {
            curr_3d_vec *= scale;
          }
          curr_3d_vec = math::normalize(curr_3d_vec);
        }
        else {
          coords_uv.append_unchecked(last_uv_co);
          r_points[r_points_size] = last_uv_co;

          curr_uv_vec = last_uv_vec;
          curr_3d_vec = last_3d_vec;
        }

        /* Send UVs to the shader and let it compute the aspect corrected angle. */
        r_angles_uv[r_points_size * 2] = atan2(curr_uv_vec.y, curr_uv_vec.x);
        r_angles_uv[r_points_size * 2 + 1] = atan2(prev_uv_vec.y, prev_uv_vec.x);
        /* Compute 3D angle here. */
        r_angles_3d[r_points_size] = univ::angle(curr_3d_vec, prev_3d_vec);

        prev_uv_vec = curr_uv_vec;
        prev_3d_vec = curr_3d_vec;

        r_points_size++;
      }

      polyfill_indices_to_buffer_3d(coords_uv, r_idx, r_idx_size, idx_offset, arena, heap);

      coords_uv.clear();
    }

    r_idx_size /= 3;

    BLI_memarena_free(arena);
    arena = nullptr;
    BLI_heap_free(heap, nullptr);
    heap = nullptr;
  };

  auto stretch_area_impl_split = [&]<ScaleType ScT>() {
    if (umesh->is_full_face_selected()) {
      stretch_area_impl.template operator()<VisibleType::FullSelected, ScT>();
    }
    else if (umesh->sync) {
      stretch_area_impl.template operator()<VisibleType::Sync, ScT>();
    }
    else {
      stretch_area_impl.template operator()<VisibleType::NonSync, ScT>();
    }
  };

  if (univ::vec_isclose(scale, scale.zzz())) {
    stretch_area_impl_split.template operator()<ScaleType::Uniform>();
  }
  else {
    stretch_area_impl_split.template operator()<ScaleType::Anisotropic>();
  }

  return r_points_size;
}
}
