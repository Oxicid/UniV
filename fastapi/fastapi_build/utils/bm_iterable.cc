/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "umesh.hh"
#include "upython.hh"
#include "utils/bm_tag.hh"
#include <BLI_vector.hh>
#include <bmesh_class.hh>
#include <cassert>
#include <cstdint>
#include <uversion.hh>

extern "C" {

DLL_EXPORT void *PyUtils_get_filtered_selected_uv_faces(UMesh *umesh, int py_faces_offset)

{
  auto set_tag_ex = [&]<VisibleType VT, SelectType ST>() -> void * {
    BMesh *bm = umesh->bm;
    Vector<void *> visible_py_faces;
    visible_py_faces.reserve(umesh->bm->totface);

    UMESH_FACES_ITER(f, umesh)
    {
      if (is_face_selected<VT, ST>(f, umesh)) {
        void *py_face = UPyBMFace_CreatePyObject(bm, f, py_faces_offset);
        visible_py_faces.append_unchecked(py_face);
      }
    };

    int64_t i = 0;
    void *py_faces = pyapi.List_New(visible_py_faces.size());
    for (void *py_face : visible_py_faces) {
      pyapi.List_SetItem(py_faces, i++, py_face);
    }
    return py_faces;
  };
  if (USE_GENERIC_UV_SYNC) {
    if (umesh->sync) {
      if (umesh->sync_valid) {
        if (umesh->is_full_face_selected()) {
          return set_tag_ex
              .template operator()<VisibleType::FullSelected, SelectType::ValidSync>();
        }
        else {
          return set_tag_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
        }
      }
      else {
        return set_tag_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (umesh->is_full_face_selected()) {
        return set_tag_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (umesh->sync) {
      return set_tag_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (!umesh->sync) {
        assert(umesh->uv_vert_select >= 0);
        if (umesh->uv_vert_select <= -1) [[unlikely]] {
          return pyapi.List_New(0);
        }

        if (USE_LEGACY_NONSYNC and umesh->elem_mode == BMElemMode::Edge) {
          assert(umesh->uv_edge_select >= 0);
          if (umesh->uv_edge_select <= -1) [[unlikely]] {
            return pyapi.List_New(0);
          }
        }
      };

      if (umesh->is_full_face_selected()) {
        return set_tag_ex
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
};

DLL_EXPORT void *PyUtils_get_filtered_visible_uv_faces(UMesh *umesh, int py_faces_offset)
{
  assert(umesh != nullptr);
  assert(umesh->bm != nullptr);

  int64_t i = 0;
  BMesh *bm = umesh->bm;

  Vector<void *> visible_py_faces;
  visible_py_faces.reserve(umesh->bm->totface);

  if (umesh->sync) {
    UMESH_FACES_ITER(f, umesh)
    {
      if (is_visible<VisibleType::Sync>(f, umesh->sync)) {
        void *py_face = UPyBMFace_CreatePyObject(bm, f, py_faces_offset);
        visible_py_faces.append_unchecked(py_face);
      }
    }
  }
  else {
    UMESH_FACES_ITER(f, umesh)
    {
      if (is_visible<VisibleType::NonSync>(f, umesh->sync)) {
        void *py_face = UPyBMFace_CreatePyObject(bm, f, py_faces_offset);
        visible_py_faces.append_unchecked(py_face);
      }
    }
  }

  void *py_faces = pyapi.List_New(visible_py_faces.size());
  for (void *py_face : visible_py_faces) {
    pyapi.List_SetItem(py_faces, i++, py_face);
  }
  return py_faces;
}

DLL_EXPORT void *PyUtils_get_filtered_unselected_uv_faces(UMesh *umesh, int py_faces_offset)

{
  auto set_tag_ex = [&]<VisibleType VT, SelectType ST>() -> void * {
    BMesh *bm = umesh->bm;
    assert(bm != nullptr);

    Vector<void *> visible_py_faces;
    visible_py_faces.reserve(bm->totface);

    UMESH_FACES_ITER(f, umesh)
    {
      if (is_visible<VT>(f, umesh->sync) and !is_face_selected<VT, ST>(f, umesh)) {
        void *py_face = UPyBMFace_CreatePyObject(bm, f, py_faces_offset);
        visible_py_faces.append_unchecked(py_face);
      }
    };

    int64_t i = 0;
    void *py_faces = pyapi.List_New(visible_py_faces.size());
    for (void *py_face : visible_py_faces) {
      pyapi.List_SetItem(py_faces, i++, py_face);
    }
    return py_faces;
  };

  if (umesh->is_full_face_selected_for_avoid_force_explicit_check()) {
    return pyapi.List_New(0);
  }

  if (USE_GENERIC_UV_SYNC) {
    if (umesh->sync) {
      if (umesh->sync_valid) {
        if (umesh->is_full_face_selected()) {
          return set_tag_ex
              .template operator()<VisibleType::FullSelected, SelectType::ValidSync>();
        }
        else {
          return set_tag_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
        }
      }
      else {
        return set_tag_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (umesh->is_full_face_selected()) {
        return set_tag_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (umesh->sync) {
      return set_tag_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (!umesh->sync) {
        assert(umesh->uv_vert_select >= 0);
        if (umesh->uv_vert_select <= -1) [[unlikely]] {
          return pyapi.List_New(0);
        }

        if (USE_LEGACY_NONSYNC and umesh->elem_mode == BMElemMode::Edge) {
          assert(umesh->uv_edge_select >= 0);
          if (umesh->uv_edge_select <= -1) [[unlikely]] {
            return pyapi.List_New(0);
          }
        }
      };

      if (umesh->is_full_face_selected()) {
        return set_tag_ex
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
};

DLL_EXPORT void *PyUtils_get_filtered_selected_uv_vert(UMesh *umesh, int py_corners_offset)
{
  auto get_sel_ex = [&]<VisibleType VT, SelectType ST>() -> void * {
    BMesh *bm = umesh->bm;
    Vector<void *> visible_py_corners;
    visible_py_corners.reserve(bm->totloop);

    UMESH_FACES_ITER(f, umesh)
    {
      if (is_visible<VT>(f, umesh->sync)) {
        FACE_CORNERS_ITER(crn, f)
        {
          if (is_vert_selected_simple<ST>(crn, umesh)) {
            void *py_crn = UPyBMLoop_CreatePyObject(bm, crn, py_corners_offset);
            visible_py_corners.append_unchecked(py_crn);
          }
        }
      }
    }
    int64_t i = 0;
    void *py_corners = pyapi.List_New(visible_py_corners.size());
    for (void *py_crn : visible_py_corners) {
      pyapi.List_SetItem(py_corners, i++, py_crn);
    }
    return py_corners;
  };

  if (!umesh->bm->totvertsel) {
    return pyapi.List_New(0);
  }

  if (USE_GENERIC_UV_SYNC) [[likely]] {
    if (umesh->sync) {
      if (umesh->sync_valid) {
        return get_sel_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
      }
      else {
        return get_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (umesh->is_full_face_selected()) {
        return get_sel_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return get_sel_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (!umesh->sync) {
      assert(umesh->uv_vert_select >= 0);
      if (umesh->uv_vert_select <= -1) [[unlikely]] {
        return pyapi.List_New(0);
      }
    };

    if (umesh->sync) {
      return get_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (umesh->is_full_face_selected()) {
        return get_sel_ex
            .template operator()<VisibleType::FullSelected, SelectType::RuntimeCheck>();
      }
      else {
        return get_sel_ex
            .template operator()<VisibleType::RuntimeCheck, SelectType::RuntimeCheck>();
      }
    };
  }
}

DLL_EXPORT void *PyUtils_get_filtered_selected_uv_edge(UMesh *umesh, int py_corners_offset)
{
  auto get_sel_ex = [&]<VisibleType VT, SelectType ST>() -> void * {
    BMesh *bm = umesh->bm;
    Vector<void *> visible_py_corners;
    visible_py_corners.reserve(bm->totloop);

    UMESH_FACES_ITER(f, umesh)
    {
      if (is_visible<VT>(f, umesh->sync)) {
        FACE_CORNERS_ITER(crn, f)
        {
          if (is_edge_selected_simple<ST>(crn, umesh)) {
            void *py_crn = UPyBMLoop_CreatePyObject(bm, crn, py_corners_offset);
            visible_py_corners.append_unchecked(py_crn);
          }
        }
      }
    }
    int64_t i = 0;
    void *py_corners = pyapi.List_New(visible_py_corners.size());
    for (void *py_crn : visible_py_corners) {
      pyapi.List_SetItem(py_corners, i++, py_crn);
    }
    return py_corners;
  };

  if (!umesh->bm->totvertsel) {
    return pyapi.List_New(0);
  }

  if (USE_GENERIC_UV_SYNC) [[likely]] {
    if (umesh->sync) {
      if (umesh->sync_valid) {
        return get_sel_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
      }
      else {
        return get_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (umesh->is_full_face_selected()) {
        return get_sel_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return get_sel_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (!umesh->sync) {
      if (USE_OLDEST_LEGACY_NONSYNC) [[unlikely]] {
        assert(umesh->uv_vert_select >= 0);
        if (umesh->uv_vert_select <= -1) [[unlikely]] {
          return pyapi.List_New(0);
        }
      }
      else {
        assert(umesh->uv_edge_select >= 0);
        if (umesh->uv_edge_select <= -1) [[unlikely]] {
          return pyapi.List_New(0);
        }
      }
    };

    if (umesh->sync) {
      return get_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (umesh->is_full_face_selected()) {
        return get_sel_ex
            .template operator()<VisibleType::FullSelected, SelectType::RuntimeCheck>();
      }
      else {
        return get_sel_ex
            .template operator()<VisibleType::RuntimeCheck, SelectType::RuntimeCheck>();
      }
    };
  }
}

DLL_EXPORT void *PyUtils_get_filtered_visible_uv_corners(UMesh *umesh, int py_corners_offset)
{
  auto get_visible_ex = [&]<VisibleType VT>() {
    BMesh *bm = umesh->bm;

    Vector<void *> visible_py_corners;
    visible_py_corners.reserve(bm->totloop);

    UMESH_FACES_ITER(f, umesh)
    {
      if (is_visible<VT>(f, umesh->sync)) {
        FACE_CORNERS_ITER(crn, f)
        {
          void *py_crn = UPyBMLoop_CreatePyObject(bm, crn, py_corners_offset);
          visible_py_corners.append_unchecked(py_crn);
        }
      }
    }

    int64_t i = 0;
    void *py_corners = pyapi.List_New(visible_py_corners.size());
    for (void *py_crn : visible_py_corners) {
      pyapi.List_SetItem(py_corners, i++, py_crn);
    }
    return py_corners;
  };

  if (umesh->is_full_face_selected()) {
    return get_visible_ex.template operator()<VisibleType::FullSelected>();
  }
  else {
    if (umesh->sync) {
      return get_visible_ex.template operator()<VisibleType::Sync>();
    }
    else {
      return get_visible_ex.template operator()<VisibleType::NonSync>();
    }
  }
}

} /* `extern "C"` */
