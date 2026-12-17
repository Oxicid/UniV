/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "bm_tag.hh"
#include "bmesh.hh"
#include "uversion.hh"
#include <assert.h>

#ifdef _WIN32
#  define DLL_EXPORT __declspec(dllexport)
#else
#  define DLL_EXPORT
#endif

#define UMESH_ITER(elem, umesh, type, iter_type) \
  for (BMIter _umesh_iter_##elem, *_umesh_iter_ptr_##elem = &_umesh_iter_##elem; \
       _umesh_iter_ptr_##elem; \
       _umesh_iter_ptr_##elem = nullptr) \
    for (type *elem = static_cast<type *>( \
             BM_iter_new(_umesh_iter_ptr_##elem, (umesh)->bm, iter_type, nullptr)); \
         elem; \
         elem = static_cast<type *>(BM_iter_step(_umesh_iter_ptr_##elem)))

#define UMESH_FACES_ITER(f, umesh) UMESH_ITER(f, umesh, BMFace, BM_FACES_OF_MESH)
#define UMESH_EDGES_ITER(e, umesh) UMESH_ITER(e, umesh, BMEdge, BM_EDGES_OF_MESH)
#define UMESH_VERTS_ITER(v, umesh) UMESH_ITER(v, umesh, BMVert, BM_VERTS_OF_MESH)

#define UMESH_ITER_ELEM(elem, data, type, iter_type) \
  for (BMIter _iter_##elem, *_iter_ptr_##elem = &_iter_##elem; _iter_ptr_##elem; \
       _iter_ptr_##elem = nullptr) \
    for (type *elem = \
             static_cast<type *>(BM_iter_new(_iter_ptr_##elem, nullptr, iter_type, data)); \
         elem; \
         elem = static_cast<type *>(BM_iter_step(_iter_ptr_##elem)))

#define FACE_CORNERS_ITER(crn, f) UMESH_ITER_ELEM(crn, f, BMLoop, BM_LOOPS_OF_FACE)
#define EDGE_CORNERS_ITER(crn, e) UMESH_ITER_ELEM(crn, e, BMLoop, BM_LOOPS_OF_EDGE)
#define VERT_CORNERS_ITER(crn, v) UMESH_ITER_ELEM(crn, v, BMLoop, BM_LOOPS_OF_VERT)

constexpr int get_crn_it_type_([[maybe_unused]] BMFace *f)
{
  return BM_LOOPS_OF_FACE;
}
constexpr int get_crn_it_type_([[maybe_unused]] BMEdge *e)
{
  return BM_LOOPS_OF_EDGE;
}
constexpr int get_crn_it_type_([[maybe_unused]] BMVert *v)
{
  return BM_LOOPS_OF_VERT;
}

#define CORNERS_ITER(elem, data) \
  for (BMIter _iter_##elem, *_iter_ptr_##elem = &_iter_##elem; _iter_ptr_##elem; \
       _iter_ptr_##elem = nullptr) \
    for (BMLoop *elem = static_cast<BMLoop *>( \
             BM_iter_new(_iter_ptr_##elem, nullptr, get_crn_it_type_(data), data)); \
         elem; \
         elem = static_cast<BMLoop *>(BM_iter_step(_iter_ptr_##elem)))

enum class BMElemMode : char {
  Vert,
  Edge,
  Face,
};

using namespace blender;

struct UMesh {
  BMesh *bm = nullptr;

  int uv = -1;
  int pinuv = -1;
  float aspect = 1.0f;
  bool sync = true;
  bool sync_valid = false;
  char _pad[2];
  BMElemMode elem_mode = {};
  int uv_vert_select = -1;
  int uv_edge_select = -1;

  const bool is_full_face_selected();
  const bool is_full_face_deselected();
  const bool is_full_edge_selected();
  const bool is_full_edge_deselected();

  const bool is_full_vert_selected();
  const bool is_full_vert_deselected();
  const bool is_full_face_selected_for_avoid_force_explicit_check();

  const bool has_selected_uv_faces();
  const bool has_selected_uv_edges();
  const bool has_selected_uv_verts();
  const bool has_partial_selected_3d_edges();
  const bool has_partial_selected_uv_faces();
  const bool has_partial_selected_uv_edges();
  const bool has_partial_selected_uv_verts();
  const bool has_full_selected_uv_faces();
  void set_corners_tag(const bool state);
  void set_faces_tag(const bool state);
  void set_visible_faces_tag();
  void set_selected_faces_tag();
  void set_non_selected_faces_tag();
  void set_tag_by_visible_corners();
  const bool has_visible_uv_faces();
};

inline const bool UMesh::is_full_face_selected()
{
  if (this->bm->totfacesel) {
    return this->bm->totfacesel == this->bm->totface;
  }
  return false;
}

inline const bool UMesh::is_full_face_deselected()
{
  return this->bm->totfacesel == 0;
}

inline const bool UMesh::is_full_edge_selected()
{
  if (this->bm->totedgesel) {
    return this->bm->totedgesel == this->bm->totedge;
  }
  return false;
}

inline const bool UMesh::is_full_edge_deselected()
{
  return this->bm->totedgesel == 0;
}

inline const bool UMesh::is_full_vert_selected()
{
  if (this->bm->totvertsel) {
    return this->bm->totvertsel == this->bm->totvert;
  }
  return false;
}

inline const bool UMesh::is_full_vert_deselected()
{
  return this->bm->totvertsel == 0;
}

/* In Vertex and Edge modes, BMFace.uv_select can be False and BMFace.select can be True.
 * This check avoids problems with such behavior by forcing explicit checking of UV selection tags.
 */
inline const bool UMesh::is_full_face_selected_for_avoid_force_explicit_check()
{
  return ((this->is_full_face_selected() and this->sync) and
          (!this->sync_valid or this->elem_mode == BMElemMode::Face));
}

inline bool get_cd_bool_data(const BMLoop *l, int offset)
{
  return *(BM_ELEM_CD_GET_BOOL_P(l, offset));
}

/*
 * The `is_selection` functions are bound to be in `umesh.hh`,
 * since it is inconvenient to pass the selection offsets for legacy sync,
 * and otherwise circular includes would occur.
 */

/* Get UV Face Selection. */
template<VisibleType VT = VisibleType::RuntimeCheck, SelectType ST = SelectType::RuntimeCheck>
inline bool is_face_selected(BMFace *f, UMesh *umesh [[maybe_unused]])
{
  assert(umesh != nullptr);

  if (!is_visible<VT>(f, umesh)) {
    return false;
  }
  [[maybe_unused]] int select_offset;
  switch (ST) {
    case (SelectType::RuntimeCheck): {
      if (USE_GENERIC_UV_SYNC) [[likely]] {
        if (umesh->sync_valid or !umesh->sync) [[likely]] {
          return (BM_elem_flag_test(f, BM_ELEM_SELECT_UV));
        }
        else {
          if constexpr (VT == VisibleType::FullSelected) {
            return true;
          }
          else {
            return (BM_elem_flag_test(f, BM_ELEM_SELECT));
          };
        };
      }
      else {
        /* Legacy case. */
        if (umesh->sync) {
          if constexpr (VT == VisibleType::FullSelected) {
            return true;
          }
          else {
            return (BM_elem_flag_test(f, BM_ELEM_SELECT));
          }
        }
        else {
          if (umesh->elem_mode != BMElemMode::Edge or USE_OLDEST_LEGACY_NONSYNC) {
            select_offset = umesh->uv_vert_select;
          }
          else {
            select_offset = umesh->uv_edge_select;
          };
          assert(select_offset >= 0);
          if (select_offset <= -1) [[unlikely]] {
            return false;
          }
          FACE_CORNERS_ITER(crn, f)
          {
            if (!get_cd_bool_data(crn, select_offset)) {
              return false;
            }
          };
          return true;
        };
      };
    };
    case (SelectType::ValidSync): {
      return (BM_elem_flag_test(f, BM_ELEM_SELECT_UV));
    };
    case (SelectType::InvalidSync): {
      if constexpr (VT == VisibleType::FullSelected) {
        return true;
      }
      else {
        return (BM_elem_flag_test(f, BM_ELEM_SELECT));
      };
    };
    case (SelectType::NonSync): {
      return (BM_elem_flag_test(f, BM_ELEM_SELECT_UV));
    };
    case (SelectType::NonSyncLegacy): {
      if (umesh->elem_mode != BMElemMode::Edge or USE_OLDEST_LEGACY_NONSYNC) {
        select_offset = umesh->uv_vert_select;
      }
      else {
        select_offset = umesh->uv_edge_select;
      }
      assert(select_offset >= 0);
      if (select_offset <= -1) {
        return false;
      }

      FACE_CORNERS_ITER(crn, f)
      {
        if (!get_cd_bool_data(crn, select_offset)) {
          return false;
        };
      }
      return true;
    };
    default:
      std::unreachable();
  }
};

/* Get UV face selection without visible check. */
template<SelectType ST = SelectType::RuntimeCheck>
inline bool is_face_selected_simple(BMFace *f, UMesh *umesh [[maybe_unused]])
{
  assert(umesh != nullptr);

  [[maybe_unused]] int select_offset;
  switch (ST) {
    case SelectType::RuntimeCheck: {
      if (USE_GENERIC_UV_SYNC) [[likely]] {
        if (umesh->sync_valid or !umesh->sync) [[likely]] {
          return (BM_elem_flag_test(f, BM_ELEM_SELECT_UV));
        }
        else {
          return (BM_elem_flag_test(f, BM_ELEM_SELECT));
        };
      }
      else {
        /* Legacy case. */
        if (umesh->sync) {
          return (BM_elem_flag_test(f, BM_ELEM_SELECT));
        }
        else {
          if (umesh->elem_mode != BMElemMode::Edge or USE_OLDEST_LEGACY_NONSYNC) {
            select_offset = umesh->uv_vert_select;
          }
          else {
            select_offset = umesh->uv_edge_select;
          };
          assert(select_offset >= 0);
          if (select_offset <= -1) [[unlikely]] {
            return false;
          }
          FACE_CORNERS_ITER(crn, f)
          {
            if (!get_cd_bool_data(crn, select_offset)) {
              return false;
            }
          };
          return true;
        };
      };
    };
    case SelectType::ValidSync:
    case SelectType::NonSync: {
      return (BM_elem_flag_test(f, BM_ELEM_SELECT_UV));
    };
    case (SelectType::InvalidSync): {
      return (BM_elem_flag_test(f, BM_ELEM_SELECT));
    };
    case (SelectType::NonSyncLegacy): {
      if (umesh->elem_mode != BMElemMode::Edge or USE_OLDEST_LEGACY_NONSYNC) {
        select_offset = umesh->uv_vert_select;
      }
      else {
        select_offset = umesh->uv_edge_select;
      }
      assert(select_offset >= 0);
      if (select_offset <= -1) {
        return false;
      }

      FACE_CORNERS_ITER(crn, f)
      {
        if (!get_cd_bool_data(crn, select_offset)) {
          return false;
        };
      }
      return true;
    };
    default:
      std::unreachable();
  }
};

/* Get UV Edge Selection.
 * NOTE: This does not check whether the face is visible.
 * It is necessary to check its visibility yourself.
 */
template<VisibleType VT = VisibleType::RuntimeCheck, SelectType ST = SelectType::RuntimeCheck>
inline bool is_edge_selected(BMLoop *crn, UMesh *umesh [[maybe_unused]])
{

  [[maybe_unused]] int select_offset;
  switch (ST) {
    case (SelectType::RuntimeCheck): {
      if (USE_GENERIC_UV_SYNC) [[likely]] {
        if (umesh->sync_valid or !umesh->sync) [[likely]] {
          return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV_EDGE));
        }
        else {
          /* Invalid sync case. */
          if constexpr (VT == VisibleType::FullSelected) {
            return true;
          }
          else {
            return (BM_elem_flag_test(crn->e, BM_ELEM_SELECT));
          };
        };
      }
      else {
        /* Legacy case. */
        if (umesh->sync) {
          if constexpr (VT == VisibleType::FullSelected) {
            return true;
          }
          else {
            return (BM_elem_flag_test(crn->e, BM_ELEM_SELECT));
          }
        }
        else {
          if (USE_OLDEST_LEGACY_NONSYNC) [[unlikely]] {
            assert(umesh->uv_vert_select >= 0);
            if (umesh->uv_vert_select <= -1) [[unlikely]] {
              return false;
            }
            return (get_cd_bool_data(crn, umesh->uv_vert_select) and
                    get_cd_bool_data(crn->next, umesh->uv_vert_select));
          }
          else {
            assert(umesh->uv_edge_select >= 0);
            if (umesh->uv_edge_select <= -1) [[unlikely]] {
              return false;
            }
            return (get_cd_bool_data(crn, umesh->uv_edge_select));
          };
        };
      };
    }
    case (SelectType::ValidSync):
    case (SelectType::NonSync): {
      return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV_EDGE));
    };
    case (SelectType::InvalidSync): {
      if constexpr (VT == VisibleType::FullSelected) {
        return true;
      }
      else {
        return (BM_elem_flag_test(crn->e, BM_ELEM_SELECT));
      };
    };
    case (SelectType::NonSyncLegacy): {
      if (USE_OLDEST_LEGACY_NONSYNC) [[unlikely]] {
        assert(umesh->uv_vert_select >= 0);
        if (umesh->uv_vert_select <= -1) [[unlikely]] {
          return false;
        }
        return (get_cd_bool_data(crn, umesh->uv_vert_select) and
                get_cd_bool_data(crn->next, umesh->uv_vert_select));
      }
      else {
        assert(umesh->uv_edge_select >= 0);
        if (umesh->uv_edge_select <= -1) [[unlikely]] {
          return false;
        }
        return (get_cd_bool_data(crn, umesh->uv_edge_select));
      };
    }
    default:
      std::unreachable();
  }
};

/* Get UV edge selection without visible check. */
template<SelectType ST = SelectType::RuntimeCheck>
inline bool is_edge_selected_simple(BMLoop *crn, UMesh *umesh [[maybe_unused]])
{

  [[maybe_unused]] int select_offset;
  switch (ST) {
    case (SelectType::RuntimeCheck): {
      if (USE_GENERIC_UV_SYNC) [[likely]] {
        if (umesh->sync_valid or !umesh->sync) [[likely]] {
          return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV_EDGE));
        }
        else {
          /* Invalid sync case. */
          return (BM_elem_flag_test(crn->e, BM_ELEM_SELECT));
        };
      }
      else {
        /* Legacy case. */
        if (umesh->sync) {
          return (BM_elem_flag_test(crn->e, BM_ELEM_SELECT));
        }
        else {
          if (USE_OLDEST_LEGACY_NONSYNC) [[unlikely]] {
            assert(umesh->uv_vert_select >= 0);
            if (umesh->uv_vert_select <= -1) [[unlikely]] {
              return false;
            }
            return (get_cd_bool_data(crn, umesh->uv_vert_select) and
                    get_cd_bool_data(crn->next, umesh->uv_vert_select));
          }
          else {
            assert(umesh->uv_edge_select >= 0);
            if (umesh->uv_edge_select <= -1) [[unlikely]] {
              return false;
            }
            return (get_cd_bool_data(crn, umesh->uv_edge_select));
          };
        };
      };
    }
    case (SelectType::ValidSync):
    case (SelectType::NonSync): {
      return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV_EDGE));
    };
    case (SelectType::InvalidSync): {
      return (BM_elem_flag_test(crn->e, BM_ELEM_SELECT));
    };
    case (SelectType::NonSyncLegacy): {
      if (USE_OLDEST_LEGACY_NONSYNC) [[unlikely]] {
        assert(umesh->uv_vert_select >= 0);
        if (umesh->uv_vert_select <= -1) [[unlikely]] {
          return false;
        }
        return (get_cd_bool_data(crn, umesh->uv_vert_select) and
                get_cd_bool_data(crn->next, umesh->uv_vert_select));
      }
      else {
        assert(umesh->uv_edge_select >= 0);
        if (umesh->uv_edge_select <= -1) [[unlikely]] {
          return false;
        }
        return (get_cd_bool_data(crn, umesh->uv_edge_select));
      };
    }
    default:
      std::unreachable();
  }
};

/* Get UV Vert Selection.
 * NOTE: This does not check whether the face is visible.
 * It is necessary to check its visibility yourself.
 */
template<VisibleType VT = VisibleType::RuntimeCheck, SelectType ST = SelectType::RuntimeCheck>
inline bool is_vert_selected(BMLoop *crn, UMesh *umesh [[maybe_unused]])
{

  [[maybe_unused]] int select_offset;
  switch (ST) {
    case (SelectType::RuntimeCheck): {
      if (USE_GENERIC_UV_SYNC) [[likely]] {
        if (umesh->sync_valid or !umesh->sync) [[likely]] {
          return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV));
        }
        else {
          /* Invalid sync case. */
          if constexpr (VT == VisibleType::FullSelected) {
            return true;
          }
          else {
            return (BM_elem_flag_test(crn->v, BM_ELEM_SELECT));
          };
        };
      }
      else {
        /* Legacy case. */
        if (umesh->sync) {
          if constexpr (VT == VisibleType::FullSelected) {
            return true;
          }
          else {
            return (BM_elem_flag_test(crn->v, BM_ELEM_SELECT));
          }
        }
        else {
          assert(umesh->uv_vert_select >= 0);
          if (umesh->uv_vert_select <= -1) [[unlikely]] {
            return false;
          }

          return (get_cd_bool_data(crn, umesh->uv_vert_select));
        };
      };
    }
    case (SelectType::ValidSync):
    case (SelectType::NonSync): {
      return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV_EDGE));
    };
    case (SelectType::InvalidSync): {
      if constexpr (VT == VisibleType::FullSelected) {
        return true;
      }
      else {
        return (BM_elem_flag_test(crn->v, BM_ELEM_SELECT));
      };
    };
    case (SelectType::NonSyncLegacy): {
      assert(umesh->uv_vert_select >= 0);
      if (umesh->uv_vert_select <= -1) [[unlikely]] {
        return false;
      }
      return get_cd_bool_data(crn, umesh->uv_vert_select);
    }
    default:
      std::unreachable();
  }
};

/* Get UV vertex selection without visible check. */
template<SelectType ST = SelectType::RuntimeCheck>
inline bool is_vert_selected_simple(BMLoop *crn, UMesh *umesh [[maybe_unused]])
{

  [[maybe_unused]] int select_offset;
  switch (ST) {
    case (SelectType::RuntimeCheck): {
      if (USE_GENERIC_UV_SYNC) [[likely]] {
        if (umesh->sync_valid or !umesh->sync) [[likely]] {
          return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV));
        }
        else {
          /* Invalid sync case. */
          return (BM_elem_flag_test(crn->v, BM_ELEM_SELECT));
        };
      }
      else {
        /* Legacy case. */
        if (umesh->sync) {
          return (BM_elem_flag_test(crn->v, BM_ELEM_SELECT));
        }
        else {
          assert(umesh->uv_vert_select >= 0);
          if (umesh->uv_vert_select <= -1) [[unlikely]] {
            return false;
          }

          return (get_cd_bool_data(crn, umesh->uv_vert_select));
        };
      }
    }
    case (SelectType::ValidSync):
    case (SelectType::NonSync): {
      return (BM_elem_flag_test(crn, BM_ELEM_SELECT_UV_EDGE));
    };
    case (SelectType::InvalidSync): {
      return (BM_elem_flag_test(crn->v, BM_ELEM_SELECT));
    };
    case (SelectType::NonSyncLegacy): {
      assert(umesh->uv_vert_select >= 0);
      if (umesh->uv_vert_select <= -1) [[unlikely]] {
        return false;
      }
      return get_cd_bool_data(crn, umesh->uv_vert_select);
    }
    default:
      std::unreachable();
  }
};
