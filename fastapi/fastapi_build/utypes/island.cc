/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "island.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_span.hh"
#include "bbox.hh"
#include "upython.hh"
#include "utils/bm_tag.hh"
#include "utils/umath.hh"
#include <iostream>

// #include <print>

using namespace blender;

template<bool select, BMElemMode EM>
static bool PyAdvIsland_is_full_elem_ex(void *py_faces, UMesh *umesh)
{
  assert(umesh != nullptr);
  assert(py_faces != nullptr);

  // std::println("\nPointer of py_faces: {:p}", static_cast<void *>(py_faces));

  auto is_full_desel = [&]<SelectType ST>() -> bool {
    bool is_selected;
    for (void *py_face : PyList_to_MutableSpan(py_faces)) {
      BMFace *f = get_elem_from_py_elem<BMFace>(py_face);

      if constexpr (EM == BMElemMode::Face) {
        is_selected = is_face_selected_simple<ST>(f, umesh);
        if constexpr (select) {
          if (!is_selected) {
            return false;
          }
        }
        /* Deselect check. */
        else {
          if (is_selected) {
            return false;
          }
        }
      }
      else {
        FACE_CORNERS_ITER(crn, f)
        {
          if constexpr (EM == BMElemMode::Vert) {
            is_selected = is_vert_selected_simple<ST>(crn, umesh);
          }
          else {
            is_selected = is_edge_selected_simple<ST>(crn, umesh);
          }

          if constexpr (select) {
            if (!is_selected) {
              return false;
            }
          }
          /* Deselect check. */
          else {
            if (is_selected) {
              return false;
            }
          }
        }
      }
    }
    return true;
  };

  if (umesh->sync and !umesh->sync_valid) {
    return is_full_desel.template operator()<SelectType::InvalidSync>();
  }
  else {
    if (USE_GENERIC_UV_SYNC) {
      return is_full_desel.template operator()<SelectType::ValidSync>();
    }
    else {
      return is_full_desel.template operator()<SelectType::NonSyncLegacy>();
    }
  }
}

template<BMElemMode EM>
static bool PyAdvIsland_is_partial_elem_select_ex(void *py_faces, UMesh *umesh)
{
  assert(umesh != nullptr);
  assert(py_faces != nullptr);

  bool has_selected = false;
  bool has_unselected = false;

  auto is_full_desel = [&]<SelectType ST>() -> bool {
    bool is_selected;
    for (void *py_face : PyList_to_MutableSpan(py_faces)) {
      BMFace *f = get_elem_from_py_elem<BMFace>(py_face);

      if constexpr (EM == BMElemMode::Face) {
        is_selected = is_face_selected_simple<ST>(f, umesh);
        if (is_selected) {
          if (has_unselected) {
            return true;
          };
          has_selected = true;
        }
        else {
          if (has_selected) {
            return true;
          };
          has_unselected = true;
        }
      }
      else {
        FACE_CORNERS_ITER(crn, f)
        {
          if constexpr (EM == BMElemMode::Vert) {
            is_selected = is_vert_selected_simple<ST>(crn, umesh);
          }
          else {
            is_selected = is_edge_selected_simple<ST>(crn, umesh);
          }

          if (is_selected) {
            if (has_unselected) {
              return true;
            };
            has_selected = true;
          }
          else {
            if (has_selected) {
              return true;
            };
            has_unselected = true;
          }
        }
      }
    }
    return false;
  };

  if (umesh->sync and !umesh->sync_valid) {
    return is_full_desel.template operator()<SelectType::InvalidSync>();
  }
  else {
    if (USE_GENERIC_UV_SYNC) {
      return is_full_desel.template operator()<SelectType::ValidSync>();
    }
    else {
      return is_full_desel.template operator()<SelectType::NonSyncLegacy>();
    }
  }
}

template<bool use_pivot = true>
bool PyAdvIsland_rotate_ex(
    void *py_faces, UMesh *umesh, float angle, [[maybe_unused]] float2 pivot, float aspect)
{
  if (univ::isclose(angle, 0.0f, 0.0001f)) {
    return false;
  }

  if (aspect <= 1.0f) {
    angle = -angle;
  }

  float2x2 rot_matrix = math::from_rotation<float2x2>(angle);
  if (aspect < 1.0f) {
    rot_matrix[1][0] /= aspect;
    rot_matrix[0][1] *= aspect;
  }
  else {
    rot_matrix[1][0] *= aspect;
    rot_matrix[0][1] /= aspect;
  }

  MutableSpan<void *> faces = PyList_to_MutableSpan(py_faces);
  int uv = umesh->uv;

  [[maybe_unused]] float2 diff = {};
  if (aspect > 1.0f) {
    if constexpr (use_pivot) {
      diff = pivot - (pivot * rot_matrix);
    }

    for (void *py_face : faces) {
      BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
      FACE_CORNERS_ITER(crn, f)
      {
        float2 &co = get_uv_co(crn, uv);
        co = (co * rot_matrix) + diff;
      }
    }
  }
  else {
    if constexpr (use_pivot) {
      diff = pivot - (rot_matrix * pivot);
    }

    for (void *py_face : faces) {
      BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
      FACE_CORNERS_ITER(crn, f)
      {
        float2 &co = get_uv_co(crn, uv);
        co = (rot_matrix * co) + diff;
      }
    }
  }

  return true;
}

template<bool with_seams, bool single_connect>
auto IslandBase::calc_iter_ex(UMesh *umesh) -> std::generator<Vector<BMFace *>>
{
  int uv = umesh->uv;
  Vector<BMFace *> island;

  UMESH_FACES_ITER(f, umesh)
  {
    /* Skip unselected and appended faces. */
    if (!BM_elem_flag_test(f, BM_ELEM_TAG)) {
      continue;
    }
    /*Tag first element in island (don't add again).*/
    BM_elem_flag_disable(f, BM_ELEM_TAG);

    /* Container collector of island elements. */
    Vector<BMFace *> parts_of_island = {f};
    /* Container for get elements from loop from `parts_of_island` .*/
    Vector<BMFace *> temp;

    /* Blank list == all faces of the island taken.*/
    while (parts_of_island.size() != 0) {
      for (BMFace *f : parts_of_island) {
        /* Running through all the neighboring faces. */
        FACE_CORNERS_ITER(crn, f)
        {
          if constexpr (with_seams == true) {
            if (BM_elem_flag_test(crn->e, BM_ELEM_SEAM)) {
              continue;
            };
          };
          BMLoop *shared_crn = crn->radial_prev;
          BMFace *ff = shared_crn->f;

          if (BM_elem_flag_test(ff, BM_ELEM_TAG)) {
            bool cmp_a = get_uv_co(crn, uv) == get_uv_co(shared_crn->next, uv);
            bool cmp_b = get_uv_co(crn->next, uv) == get_uv_co(shared_crn, uv);

            if constexpr (single_connect) {
              if (cmp_a or cmp_b) [[likely]] {
                temp.append(ff);
                BM_elem_flag_disable(ff, BM_ELEM_TAG);
              }
            }
            else {
              if (cmp_a and cmp_b) [[likely]] {
                temp.append(ff);
                BM_elem_flag_disable(ff, BM_ELEM_TAG);
              }
            }
          }
        }
      }

      island.extend(parts_of_island);
      parts_of_island = temp;
      temp.clear();
    };
    co_yield island;
    island = {};
  };
};

extern "C" {

/* Full Selected. */
DLL_EXPORT bool PyAdvIsland_is_full_face_selected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<true, BMElemMode::Face>(py_faces, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_edge_selected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<true, BMElemMode::Edge>(py_faces, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_vert_selected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<true, BMElemMode::Vert>(py_faces, umesh);
}

/* Full Deselected. */
DLL_EXPORT bool PyAdvIsland_is_full_face_deselected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<false, BMElemMode::Face>(py_faces, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_edge_deselected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<false, BMElemMode::Edge>(py_faces, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_vert_deselected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<false, BMElemMode::Vert>(py_faces, umesh);
}

/* Partial Selected*/
DLL_EXPORT bool PyAdvIsland_is_partial_face_selected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_partial_elem_select_ex<BMElemMode::Face>(py_faces, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_partial_edge_selected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_partial_elem_select_ex<BMElemMode::Edge>(py_faces, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_partial_vert_selected(void *py_faces, UMesh *umesh)
{
  return PyAdvIsland_is_partial_elem_select_ex<BMElemMode::Vert>(py_faces, umesh);
}

DLL_EXPORT BBox PyAdvIsland_calc_bbox(void *py_faces, UMesh *umesh)
{

  BBox bb = {};
  int uv = umesh->uv;
  assert(!bb.is_valid());

  for (void *py_face : PyList_to_MutableSpan(py_faces)) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    FACE_CORNERS_ITER(crn, f)
    {
      float2 co = get_uv_co(crn, uv);
      // assert(co != float2(0.0f, 0.0f));
      bb.add(co);
    }
  }
  assert(bb.is_valid());
  return bb;
}

DLL_EXPORT bool PyAdvIsland_move(void *py_faces, UMesh *umesh, float2 delta)
{
  if (univ::vec_isclose_to_zero(delta)) {
    return false;
  }

  int uv = umesh->uv;

  for (void *py_face : PyList_to_MutableSpan(py_faces)) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    FACE_CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co += delta;
    }
  }
  return true;
}

DLL_EXPORT bool PyAdvIsland_rotate(
    void *py_faces, UMesh *umesh, float angle, float2 pivot, float aspect)
{
  return PyAdvIsland_rotate_ex<true>(py_faces, umesh, angle, pivot, aspect);
}

DLL_EXPORT bool PyAdvIsland_rotate_simple(void *py_faces, UMesh *umesh, float angle, float aspect)
{
  return PyAdvIsland_rotate_ex<false>(py_faces, umesh, -angle, float2{}, aspect);
}

DLL_EXPORT bool PyAdvIsland_scale(void *py_faces, UMesh *umesh, float2 scale, float2 pivot)
{
  if (univ::vec_isclose_to_uniform(scale)) {
    return false;
  }

  float2 diff = pivot - pivot * scale;
  int uv = umesh->uv;

  for (void *py_face : PyList_to_MutableSpan(py_faces)) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    FACE_CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co = co * scale + diff;
    }
  }
  return true;
}

DLL_EXPORT bool PyAdvIsland_scale_simple(void *py_faces, UMesh *umesh, float2 scale)
{
  if (univ::vec_isclose_to_uniform(scale)) {
    return false;
  }

  int uv = umesh->uv;

  for (void *py_face : PyList_to_MutableSpan(py_faces)) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    FACE_CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co *= scale;
    }
  }
  return true;
}

DLL_EXPORT bool PyAdvIsland_scale_with_move(
    void *py_faces, UMesh *umesh, float2 scale, float2 delta, float2 pivot)
{
  if (univ::vec_isclose_to_uniform(scale) and univ::vec_isclose_to_zero(delta)) {
    return false;
  }

  float2 diff = pivot - pivot * scale;
  diff += delta;
  int uv = umesh->uv;

  for (void *py_face : PyList_to_MutableSpan(py_faces)) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    FACE_CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co = co * scale + diff;
    }
  }
  return true;
}

DLL_EXPORT bool PyAdvIsland_has_flip_with_noflip(void *py_faces, UMesh *umesh)
{
  MutableSpan<void *> faces = PyList_to_MutableSpan(py_faces);
  if (faces.size() == 0) [[unlikely]] {
    return false;
  }
  int uv = umesh->uv;
  BMFace *f = get_elem_from_py_elem<BMFace>(faces.last());
  bool is_flipped = BM_face_calc_area_uv_signed(f, uv) < 0.0f;

  for (void *py_face : faces) {
    f = get_elem_from_py_elem<BMFace>(py_face);
    if (is_flipped != (BM_face_calc_area_uv_signed(f, uv) < 0.0f)) {
      return true;
    }
  }
  return false;
}

DLL_EXPORT float PyAdvIsland_calc_area_uv(void *py_faces, UMesh *umesh)
{
  float area = 0.0;
  int uv = umesh->uv;

  for (void *py_face : PyList_to_MutableSpan(py_faces)) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);

    area += BM_face_calc_area_uv(f, uv);
  }
  return area;
}

DLL_EXPORT float PyAdvIsland_calc_area_3d(void *py_faces,
                                          void *py_tris,
                                          UMesh *umesh,
                                          const float3 scale,
                                          bool areas_to_weight,
                                          float *r_weight,
                                          int &r_weight_size)
{

  auto calc_area_3d = [&]<bool need_scale, bool is_non_anisotropic_scale>() -> float {
    float w;
    float area = 0.0f;
    if (areas_to_weight) {
      MutableSpan<void *> tris = PyList_to_MutableSpan(py_tris);
      assert(r_weight_size == 0);
      assert(r_weight != nullptr);
      assert(tris.size() != 0 && "AdvIsland.calc_area_3d. Calculate Tris.");

      for (void *tuple_tri : tris) {
        MutableSpan<void *> tri = MutableSpan_from_PyTuple(tuple_tri);
        assert(tri.size() == 3);

        BMLoop *a = get_elem_from_py_elem<BMLoop>(tri[0]);
        BMLoop *b = get_elem_from_py_elem<BMLoop>(tri[1]);
        BMLoop *c = get_elem_from_py_elem<BMLoop>(tri[2]);

        if constexpr (need_scale) {
          if constexpr (is_non_anisotropic_scale) {
            w = math::area_tri<float>(a->v->co, b->v->co, c->v->co) * abs(scale.x);
          }
          else {
            w = math::area_tri<float>(a->v->co * scale, b->v->co * scale, c->v->co * scale);
          }
        }
        else {
          w = math::area_tri<float>(a->v->co, b->v->co, c->v->co);
        }
        r_weight[r_weight_size++] = w;
        area += w;
      }
    }
    else {
      float scale_matrix[3][3];
      size_to_mat3(scale_matrix, scale);
      for (void *py_face : PyList_to_MutableSpan(py_faces)) {
        BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
        if constexpr (need_scale and !is_non_anisotropic_scale) {
          area += BM_face_calc_area_with_mat3(f, scale_matrix);
        }
        else {
          area += BM_face_calc_area(f);
        }
      }
      if constexpr (need_scale and is_non_anisotropic_scale) {
        area *= pow(abs(scale.x), 2.0f);
      }
    }
    return area;
  };

  bool need_scale_ex = !univ::vec_isclose_to_uniform(scale);
  if (!need_scale_ex) {
    return calc_area_3d.template operator()<false, false>();
  }
  else {
    bool is_non_anisotropic_scale_ex = univ::vec_isclose(scale, scale.xxx());
    if (is_non_anisotropic_scale_ex) {
      return calc_area_3d.template operator()<true, true>();
    }
    else {
      return calc_area_3d.template operator()<true, false>();
    }
  }
}

DLL_EXPORT void PyAdvIsland_flat_3d_coords_to_numpy(void *py_tris_3d, float3 *r_array)
{
  MutableSpan<void *> tris_3d = PyList_to_MutableSpan(py_tris_3d);
  assert(tris_3d.size() != 0 && "AdvIsland.flat_3d_coords_to_numpy. Calculate Tris.");

  int i = 0;
  for (void *tuple_tri : tris_3d) {
    MutableSpan<void *> tri = MutableSpan_from_PyTuple(tuple_tri);
    assert(tri.size() == 3);
    for (void *py_co_3d : tri) {
      float3 *co_3d = MU_Vector_from_py<float3>(py_co_3d);
      r_array[i++] = *co_3d;
    }
  }
}

DLL_EXPORT void PyAdvIsland_uv_coord_triplet_from_tris_to_numpy(void *py_tris_uv, float2 *r_array)
{
  MutableSpan<void *> tris_uv = PyList_to_MutableSpan(py_tris_uv);
  assert(tris_uv.size() != 0 && "AdvIsland.uv_coord_triplet_from_tris_to_numpy. Calculate Tris.");

  int i = 0;
  for (void *tuple_tri : tris_uv) {
    MutableSpan<void *> tri = MutableSpan_from_PyTuple(tuple_tri);
    assert(tri.size() == 3);
    for (void *py_co_uv : tri) {
      float2 *co_uv = MU_Vector_from_py<float2>(py_co_uv);
      r_array[i++] = *co_uv;
    }
  }
}

DLL_EXPORT void *IslandBase_calc_iter_ex(UMesh *umesh,
                                         bool with_seams,
                                         bool single_connect,
                                         int py_faces_offset)
{
  auto calc_iter_ex = [&]<bool with_seams_, bool _single_connect>() -> void * {
    Vector<void *> tmp_py_islands;

    for (Vector<BMFace *> isl : IslandBase::calc_iter_ex<with_seams_, _single_connect>(umesh)) {
      void *py_isl = pyapi.List_New(isl.size());
      for (int i = 0; i < isl.size(); i++) {
        BMFace *f = isl[i];

        void *py_face = UPyBMFace_CreatePyObject(umesh->bm, f, py_faces_offset);
        pyapi.List_SetItem(py_isl, i, py_face);
      }
      tmp_py_islands.append(py_isl);
    }

    void *py_islands = pyapi.List_New(tmp_py_islands.size());
    for (int i = 0; i < tmp_py_islands.size(); i++) {
      void *py_isl = tmp_py_islands[i];
      pyapi.List_SetItem(py_islands, i, py_isl);
    }
    return py_islands;
  };

  if (with_seams) {
    if (single_connect) {
      return calc_iter_ex.template operator()<true, true>();
    }
    else {
      return calc_iter_ex.template operator()<true, false>();
    }
  }
  else {
    if (single_connect) {
      return calc_iter_ex.template operator()<false, true>();
    }
    else {
      return calc_iter_ex.template operator()<false, false>();
    }
  }
}

DLL_EXPORT void List_MU_Vectors_move(void *py_list, void *py_delta)
{
  float2 delta = *MU_Vector_from_py<float2>(py_delta);
  for (void *py_vector : PyList_to_MutableSpan(py_list)) {
    float2 *co = MU_Vector_from_py<float2>(py_vector);
    (*co) += delta;
  }
}

}; /* `extern C` */
