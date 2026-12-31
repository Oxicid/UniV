/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "umesh.hh"
#include "utils/bm_tag.hh"

#ifdef _WIN32
#  define DLL_EXPORT __declspec(dllexport)
#else
#  define DLL_EXPORT
#endif

[[nodiscard]] const bool UMesh::has_selected_uv_faces()
{
  auto has_sel_ex = [&]<VisibleType VT, SelectType ST>() -> bool {
    UMESH_FACES_ITER(f, this)
    {
      if (is_face_selected<VT, ST>(f, this)) {
        return true;
      }
    }
    return false;
  };

  if (!this->bm->totfacesel) {
    return false;
  }

  if (this->sync) {
    /* Return `true` for legacy sync or invalidate sync - immediantly. */
    if (!USE_GENERIC_UV_SYNC or !this->sync_valid) {
      return true;
    }
  }

  if (USE_GENERIC_UV_SYNC) [[likely]] {
    if (this->sync) {
      return has_sel_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
    }
    else {
      if (this->is_full_face_selected()) {
        return has_sel_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return has_sel_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (!this->sync) {
      assert(this->uv_vert_select >= 0);
      if (this->uv_vert_select <= -1) [[unlikely]] {
        return false;
      }

      if (USE_LEGACY_NONSYNC and this->elem_mode == BMElemMode::Edge) {
        assert(this->uv_edge_select >= 0);
        if (this->uv_edge_select <= -1) [[unlikely]] {
          return false;
        }
      }
    };
    if (this->sync) {
      return has_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (this->is_full_face_selected()) {
        return has_sel_ex
            .template operator()<VisibleType::FullSelected, SelectType::RuntimeCheck>();
      }
      else {
        return has_sel_ex
            .template operator()<VisibleType::RuntimeCheck, SelectType::RuntimeCheck>();
      }
    };
  }
};

[[nodiscard]] const bool UMesh::has_selected_uv_edges()
{
  auto has_sel_ex = [&]<VisibleType VT, SelectType ST>() -> bool {
    UMESH_EDGES_ITER(e, this)
    {
      if constexpr (VT != VisibleType::FullSelected) {
        if (!BM_elem_flag_test(e, BM_ELEM_SELECT)) {
          continue;
        }
      }

      EDGE_CORNERS_ITER(crn, e)
      {
        if (is_edge_selected<VT, ST>(crn, this)) {
          if (is_visible<VT>(crn->f, this->sync)) {
            return true;
          }
        }
      }
    }
    return false;
  };

  if (!this->bm->totedgesel) {
    return false;
  }

  if (this->sync) {
    if (this->bm->totfacesel) {
      /* Return `true` for legacy sync or invalidate sync - immediantly. */
      if (!USE_GENERIC_UV_SYNC or !this->sync_valid or this->is_full_face_selected()) {
        return true;
      }
    }
  }

  if (USE_GENERIC_UV_SYNC) [[likely]] {
    if (this->sync) {
      if (this->sync_valid) {
        return has_sel_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
      }
      else {
        return has_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (this->is_full_face_selected()) {
        return has_sel_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return has_sel_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (!this->sync) {
      if (USE_OLDEST_LEGACY_NONSYNC) {
        assert(this->uv_vert_select >= 0);
        if (this->uv_vert_select <= -1) [[unlikely]] {
          return false;
        }
      }

      if (USE_LEGACY_NONSYNC) {
        assert(this->uv_edge_select >= 0);
        if (this->uv_edge_select <= -1) [[unlikely]] {
          return false;
        }
      }
    };

    if (this->sync) {
      return has_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (this->is_full_face_selected()) {
        return has_sel_ex
            .template operator()<VisibleType::FullSelected, SelectType::RuntimeCheck>();
      }
      else {
        return has_sel_ex
            .template operator()<VisibleType::RuntimeCheck, SelectType::RuntimeCheck>();
      }
    };
  }
};

[[nodiscard]] const bool UMesh::has_selected_uv_verts()
{
  auto has_sel_ex = [&]<VisibleType VT, SelectType ST>() -> bool {
    UMESH_VERTS_ITER(v, this)
    {
      if constexpr (VT != VisibleType::FullSelected) {
        if (!BM_elem_flag_test(v, BM_ELEM_SELECT)) {
          continue;
        }
      }

      VERT_CORNERS_ITER(crn, v)
      {
        if (is_vert_selected<VT, ST>(crn, this)) {
          if (is_visible<VT>(crn->f, this->sync)) {
            return true;
          }
        }
      }
    }
    return false;
  };

  if (!this->bm->totvertsel) {
    return false;
  }

  if (this->sync) {
    if (this->bm->totfacesel) {
      /* Return `true` for legacy sync or invalidate sync - immediantly. */
      if (!USE_GENERIC_UV_SYNC or !this->sync_valid or this->is_full_face_selected()) {
        return true;
      }
    }
  }

  if (USE_GENERIC_UV_SYNC) [[likely]] {
    if (this->sync) {
      if (this->sync_valid) {
        return has_sel_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
      }
      else {
        return has_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (this->is_full_face_selected()) {
        return has_sel_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return has_sel_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (!this->sync) {
      assert(this->uv_vert_select >= 0);
      if (this->uv_vert_select <= -1) [[unlikely]] {
        return false;
      }
    };

    if (this->sync) {
      return has_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (this->is_full_face_selected()) {
        return has_sel_ex
            .template operator()<VisibleType::FullSelected, SelectType::RuntimeCheck>();
      }
      else {
        return has_sel_ex
            .template operator()<VisibleType::RuntimeCheck, SelectType::RuntimeCheck>();
      }
    };
  }
};

[[nodiscard]] const bool UMesh::has_partial_selected_3d_edges()
{
  assert(this->sync);
  if (this->is_full_edge_selected() or this->is_full_edge_deselected()) {
    return false;
  }
  UMESH_EDGES_ITER(e, this)
  {
    if (!BM_elem_flag_test(e, BM_ELEM_HIDDEN)) {
      if (!BM_elem_flag_test(e, BM_ELEM_SELECT)) {
        return true;
      }
    }
  }
  return false;
}

[[nodiscard]] const bool UMesh::has_partial_selected_uv_faces()
{
  if (this->sync) {
    if (this->is_full_face_deselected() or
        this->is_full_face_selected_for_avoid_force_explicit_check())
    {
      return false;
    }
  }
  else {
    if (this->is_full_face_deselected()) {
      return false;
    }
  }

  auto has_part_sel = [&]<VisibleType VT, SelectType ST>() -> bool {
    bool has_selected = false;
    bool has_unselected = false;

    UMESH_FACES_ITER(f, this)
    {
      if (is_visible<VT>(f, this->sync)) {
        if (is_face_selected<VT, ST>(f, this)) {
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
    return false;
  };

  if (USE_GENERIC_UV_SYNC) {
    if (this->sync) {
      if (this->sync_valid) {
        return has_part_sel.template operator()<VisibleType::Sync, SelectType::ValidSync>();
      }
      else {
        return has_part_sel.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (this->is_full_face_selected()) {
        return has_part_sel.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return has_part_sel.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (this->sync) {
      return has_part_sel.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (!this->sync) {
        assert(this->uv_vert_select >= 0);
        if (this->uv_vert_select <= -1) [[unlikely]] {
          return false;
        }

        if (USE_LEGACY_NONSYNC and this->elem_mode == BMElemMode::Edge) {
          assert(this->uv_edge_select >= 0);
          if (this->uv_edge_select <= -1) [[unlikely]] {
            return false;
          }
        }
      };

      if (this->is_full_face_selected()) {
        return has_part_sel
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return has_part_sel.template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
}

[[nodiscard]] const bool UMesh::has_partial_selected_uv_edges()
{
  if (this->sync) {
    if (this->is_full_edge_deselected() or
        this->is_full_face_selected_for_avoid_force_explicit_check())
    {
      return false;
    }
  }
  else {
    if (this->is_full_face_deselected()) {
      return false;
    }
  }

  auto has_part_sel = [&]<VisibleType VT, SelectType ST>() -> bool {
    bool has_selected = false;
    bool has_unselected = false;

    UMESH_FACES_ITER(f, this)
    {
      if (is_visible<VT>(f, this->sync)) {

        FACE_CORNERS_ITER(crn, f)
        {
          if (is_edge_selected<VT, ST>(crn, this)) {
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

  if (USE_GENERIC_UV_SYNC) {
    if (this->sync) {
      if (this->sync_valid) {
        if (this->is_full_face_selected()) {
          return has_part_sel
              .template operator()<VisibleType::FullSelected, SelectType::ValidSync>();
        }
        else {
          return has_part_sel.template operator()<VisibleType::Sync, SelectType::ValidSync>();
        }
      }
      else {
        return has_part_sel.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (this->is_full_face_selected()) {
        return has_part_sel.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return has_part_sel.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (this->sync) {
      return has_part_sel.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (!this->sync) {
        assert(this->uv_vert_select >= 0);
        if (this->uv_vert_select <= -1) [[unlikely]] {
          return false;
        }

        if (USE_LEGACY_NONSYNC and this->elem_mode == BMElemMode::Edge) {
          assert(this->uv_edge_select >= 0);
          if (this->uv_edge_select <= -1) [[unlikely]] {
            return false;
          }
        }
      };

      if (this->is_full_face_selected()) {
        return has_part_sel
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return has_part_sel.template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
}

[[nodiscard]] const bool UMesh::has_partial_selected_uv_verts()
{
  if (this->sync) {
    if (this->is_full_vert_deselected() or
        this->is_full_face_selected_for_avoid_force_explicit_check())
    {
      return false;
    }
  }
  else {
    if (this->is_full_face_deselected()) {
      return false;
    }
  }

  auto has_part_sel = [&]<VisibleType VT, SelectType ST>() -> bool {
    bool has_selected = false;
    bool has_unselected = false;

    UMESH_FACES_ITER(f, this)
    {
      if (is_visible<VT>(f, this->sync)) {

        FACE_CORNERS_ITER(crn, f)
        {
          if (is_vert_selected<VT, ST>(crn, this)) {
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

  if (USE_GENERIC_UV_SYNC) {
    if (this->sync) {
      if (this->sync_valid) {
        if (this->is_full_face_selected()) {
          return has_part_sel
              .template operator()<VisibleType::FullSelected, SelectType::ValidSync>();
        }
        else {
          return has_part_sel.template operator()<VisibleType::Sync, SelectType::ValidSync>();
        }
      }
      else {
        return has_part_sel.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (this->is_full_face_selected()) {
        return has_part_sel.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return has_part_sel.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (this->sync) {
      return has_part_sel.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (!this->sync) {
        assert(this->uv_vert_select >= 0);
        if (this->uv_vert_select <= -1) [[unlikely]] {
          return false;
        }
      };

      if (this->is_full_face_selected()) {
        return has_part_sel
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return has_part_sel.template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
}

[[nodiscard]] const bool UMesh::has_full_selected_uv_faces()
{
  if (this->is_full_face_deselected()) {
    return false;
  }
  if (this->is_full_face_selected_for_avoid_force_explicit_check()) {
    return true;
  }

  auto has_full_sel_ex = [&]<VisibleType VT, SelectType ST>() -> bool {
    UMESH_FACES_ITER(f, this)
    {
      if (!is_face_selected<VT, ST>(f, this)) {
        return false;
      }
    }
    return true;
  };

  if (USE_GENERIC_UV_SYNC) [[likely]] {
    if (this->sync) {
      if (this->sync_valid) {
        if (this->is_full_face_selected()) {
          return has_full_sel_ex
              .template operator()<VisibleType::FullSelected, SelectType::ValidSync>();
        }
        else {
          return has_full_sel_ex.template operator()<VisibleType::Sync, SelectType::ValidSync>();
        }
      }
      else {
        return has_full_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
      }
    }
    else {
      if (this->is_full_face_selected()) {
        return has_full_sel_ex
            .template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return has_full_sel_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }

  /* Legacy case. */
  else {
    if (this->sync) {
      return has_full_sel_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {

      assert(this->uv_vert_select >= 0);
      if (this->uv_vert_select <= -1) [[unlikely]] {
        return false;
      }

      if (this->is_full_face_selected()) {
        return has_full_sel_ex
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return has_full_sel_ex
            .template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
};

void UMesh::set_corners_tag(const bool state)
{
  UMESH_FACES_ITER(f, this)
  {
    FACE_CORNERS_ITER(crn, f)
    {
      BM_elem_flag_set(crn, BM_ELEM_TAG, state);
    }
  }
}

void UMesh::set_faces_tag(const bool state)
{
  UMESH_FACES_ITER(f, this)
  {
    BM_elem_flag_set(f, BM_ELEM_TAG, state);
  }
}

void UMesh::set_visible_faces_tag()
{
  if (this->is_full_face_selected()) {
    this->set_faces_tag(true);
  }
  else {
    if (this->sync) {
      UMESH_FACES_ITER(f, this)
      {
        const bool tag = is_visible<VisibleType::Sync>(f, this->sync);
        BM_elem_flag_set(f, BM_ELEM_TAG, tag);
      }
    }
    else {
      UMESH_FACES_ITER(f, this)
      {
        const bool tag = is_visible<VisibleType::NonSync>(f, this->sync);
        BM_elem_flag_set(f, BM_ELEM_TAG, tag);
      }
    }
  }
}

void UMesh::set_selected_faces_tag()
{

  auto set_tag_ex = [&]<VisibleType VT, SelectType ST>() {
    UMESH_FACES_ITER(f, this)
    {
      const bool tag = is_face_selected<VT, ST>(f, this);
      BM_elem_flag_set(f, BM_ELEM_TAG, tag);
    }
  };

  if (USE_GENERIC_UV_SYNC) {
    if (this->sync) {
      if (this->sync_valid) {
        if (this->is_full_face_selected()) {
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
      if (this->is_full_face_selected()) {
        return set_tag_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (this->sync) {
      return set_tag_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (!this->sync) {
        assert(this->uv_vert_select >= 0);
        if (this->uv_vert_select <= -1) [[unlikely]] {
          UMESH_FACES_ITER(f, this)
          {
            BM_elem_flag_set(f, BM_ELEM_TAG, false);
          }
          return;
        }

        if (USE_LEGACY_NONSYNC and this->elem_mode == BMElemMode::Edge) {
          assert(this->uv_edge_select >= 0);
          if (this->uv_edge_select <= -1) [[unlikely]] {
            UMESH_FACES_ITER(f, this)
            {
              BM_elem_flag_set(f, BM_ELEM_TAG, false);
            }
            return;
          }
        }
      };

      if (this->is_full_face_selected()) {
        return set_tag_ex
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
}

void UMesh::set_non_selected_faces_tag()
{

  auto set_tag_ex = [&]<VisibleType VT, SelectType ST>() {
    UMESH_FACES_ITER(f, this)
    {
      const bool tag = is_visible<VT>(f, this->sync) and !is_face_selected<VT, ST>(f, this);
      BM_elem_flag_set(f, BM_ELEM_TAG, tag);
    }
  };

  if (USE_GENERIC_UV_SYNC) {
    if (this->sync) {
      if (this->sync_valid) {
        if (this->is_full_face_selected()) {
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
      if (this->is_full_face_selected()) {
        return set_tag_ex.template operator()<VisibleType::FullSelected, SelectType::NonSync>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSync>();
      }
    }
  }
  else {
    if (this->sync) {
      return set_tag_ex.template operator()<VisibleType::Sync, SelectType::InvalidSync>();
    }
    else {
      if (!this->sync) {
        assert(this->uv_vert_select >= 0);
        if (this->uv_vert_select <= -1) [[unlikely]] {
          this->set_faces_tag(false);
          return;
        }

        if (USE_LEGACY_NONSYNC and this->elem_mode == BMElemMode::Edge) {
          assert(this->uv_edge_select >= 0);
          if (this->uv_edge_select <= -1) [[unlikely]] {
            this->set_faces_tag(false);
            return;
          }
        }
      };

      if (this->is_full_face_selected()) {
        return set_tag_ex
            .template operator()<VisibleType::FullSelected, SelectType::NonSyncLegacy>();
      }
      else {
        return set_tag_ex.template operator()<VisibleType::NonSync, SelectType::NonSyncLegacy>();
      }
    }
  }
}

void UMesh::set_tag_by_visible_corners()
{
  auto tag_visible_ex = [&]<VisibleType VT>() {
    UMESH_FACES_ITER(f, this)
    {
      bool state = is_visible<VT>(f, this);
      FACE_CORNERS_ITER(crn, f)
      {
        BM_elem_flag_set(crn, BM_ELEM_TAG, state);
      }
    }
  };

  if (this->is_full_face_selected()) {
    this->set_corners_tag(true);
  }
  else {
    if (this->sync) {
      tag_visible_ex.template operator()<VisibleType::Sync>();
    }
    else {
      tag_visible_ex.template operator()<VisibleType::NonSync>();
    }
  }
}

const bool UMesh::has_visible_uv_faces()
{
  if (this->bm->totfacesel) {
    return true;
  }
  if (this->sync) {
    UMESH_FACES_ITER(f, this)
    {
      if (!BM_elem_flag_test(f, BM_ELEM_HIDDEN)) {
        return true;
      }
    }
  }
  return false;
}

extern "C" {

DLL_EXPORT bool UMesh_has_selected_uv_faces(UMesh *umesh)
{
  return umesh->has_selected_uv_faces();
}

DLL_EXPORT bool UMesh_has_selected_uv_edges(UMesh *umesh)
{
  return umesh->has_selected_uv_edges();
}

DLL_EXPORT bool UMesh_has_selected_uv_verts(UMesh *umesh)
{
  return umesh->has_selected_uv_verts();
}

DLL_EXPORT bool UMesh_has_partial_selected_3d_edges(UMesh *umesh)
{
  return umesh->has_partial_selected_3d_edges();
}

DLL_EXPORT bool UMesh_has_partial_selected_uv_faces(UMesh *umesh)
{
  return umesh->has_partial_selected_uv_faces();
}

DLL_EXPORT bool UMesh_has_partial_selected_uv_edges(UMesh *umesh)
{
  return umesh->has_partial_selected_uv_edges();
}
DLL_EXPORT bool UMesh_has_partial_selected_uv_verts(UMesh *umesh)
{
  return umesh->has_partial_selected_uv_verts();
}

DLL_EXPORT bool UMesh_has_full_selected_uv_faces(UMesh *umesh)
{
  return umesh->has_full_selected_uv_faces();
}

DLL_EXPORT bool UMesh_has_visible_uv_faces(UMesh *umesh)
{
  assert(umesh != nullptr);
  return umesh->has_visible_uv_faces();
}

DLL_EXPORT void UMesh_set_corners_tag(UMesh *umesh, const bool state)
{
  assert(umesh != nullptr);
  umesh->set_corners_tag(state);
}

DLL_EXPORT void UMesh_set_faces_tag(UMesh *umesh, const bool state)
{
  assert(umesh != nullptr);
  umesh->set_faces_tag(state);
}

DLL_EXPORT void UMesh_set_visible_faces_tag(UMesh *umesh)
{
  assert(umesh != nullptr);
  umesh->set_visible_faces_tag();
}

DLL_EXPORT void UMesh_set_selected_faces_tag(UMesh *umesh)
{
  assert(umesh != nullptr);
  umesh->set_selected_faces_tag();
}

DLL_EXPORT void UMesh_set_non_selected_faces_tag(UMesh *umesh)
{
  assert(umesh != nullptr);
  umesh->set_non_selected_faces_tag();
}
DLL_EXPORT void UMesh_set_tag_by_visible_corners(UMesh *umesh)
{
  assert(umesh != nullptr);
  umesh->set_tag_by_visible_corners();
}
};
