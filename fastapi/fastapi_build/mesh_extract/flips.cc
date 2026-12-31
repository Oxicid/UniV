/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "BLI_heap.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"
#include "BLI_polyfill_2d_beautify.hh"

#include "umesh.hh"
#include <BLI_math_geom_c.hh>
#include <BLI_math_vector_types.hh>
#include <BLI_sys_types.hh>
#include <iostream>
#include <utils/bm_tag.hh>

template<VisibleType VT> int extract_data_flipped2d_impl(UMesh *umesh, float2 *r_array)
{
  int total_tris = 0;

  float2 *arrptr = r_array;
  const int uv = umesh->uv;

  MemArena *arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, "param polyfill arena");
  Heap *heap = BLI_heap_new_ex(BLI_POLYFILL_ALLOC_NGON_RESERVE);

  UMESH_FACES_ITER(f, umesh)
  {
    if (!is_visible<VT>(f, umesh)) {
      continue;
    }

    float2 *projverts = static_cast<float2 *>(
        BLI_memarena_alloc(arena, sizeof(*projverts) * size_t(f->len)));

    int i = 0;
    FACE_CORNERS_ITER(crn, f)
    {
      projverts[i++] = get_uv_co(crn, uv);
    }

    float area = area_poly_signed_v2(reinterpret_cast<float (*)[2]>(projverts), f->len);
    if (area < 0.0f) {
      uint nfilltri = f->len - 2;
      total_tris += nfilltri;

      uint(*tris)[3] = static_cast<uint(*)[3]>(
          BLI_memarena_alloc(arena, sizeof(*tris) * size_t(nfilltri)));

      BLI_polyfill_calc_arena(reinterpret_cast<float (*)[2]>(projverts), f->len, 1, tris, arena);

      /* Beautify helps avoid thin triangles that give numerical problems. */
      BLI_polyfill_beautify(reinterpret_cast<float (*)[2]>(projverts), f->len, tris, arena, heap);

      for (int j = 0; j < nfilltri; j++) {
        uint *tri = tris[j];

        arrptr[0] = projverts[tri[0]];
        arrptr[1] = projverts[tri[1]];
        arrptr[2] = projverts[tri[2]];
        arrptr += 3;
      }

      BLI_memarena_clear(arena);
    }
  }

  BLI_memarena_free(arena);
  arena = nullptr;
  BLI_heap_free(heap, nullptr);
  heap = nullptr;

  return total_tris;
}

extern "C" {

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
}
