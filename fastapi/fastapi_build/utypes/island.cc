/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "island.hh"
#include "BBox.hh"
#include "BLI_span.hh"
#include "umath.hh"
// #include <print>

using namespace blender;

template<typename T> inline T *get_elem_from_py_elem(void *py_elem)
{
  return *reinterpret_cast<T **>(reinterpret_cast<char *>(py_elem) + Py_BM_elem_offset);
}

/*

    def is_partial_vert_selected(self):
        if self.umesh.sync and not self.umesh.sync_valid:
            return not utils.all_equal(v.select for face in self for v in face.verts)

        if USE_GENERIC_UV_SYNC:
            return not utils.all_equal(crn.uv_select_vert for face in self for crn in face.loops)
        else:
            uv = self.umesh.uv
            return not utils.all_equal(crn[uv].select for face in self for crn in face.loops)

    def is_partial_edge_selected(self):
        if self.umesh.sync and not self.umesh.sync_valid:
            return not utils.all_equal(e.select for face in self for e in face.edges)

        if USE_GENERIC_UV_SYNC:
            return not utils.all_equal(
                crn.uv_select_edge for face in self for crn in face.loops
            )
        else:
            uv = self.umesh.uv
            return not utils.all_equal(crn[uv].select_edge for face in self for crn in face.loops)

    def is_partial_face_selected(self) -> bool:
        if self.umesh.sync and not self.umesh.sync_valid:
            return not utils.all_equal(f.select for f in self)

        if USE_GENERIC_UV_SYNC:
            return not utils.all_equal(f.uv_select for f in self)
        else:
            uv = self.umesh.uv
            return not utils.all_equal(all(crn[uv].select_edge for crn in face.loops) for face in
   self)


*/

template<bool select, BMElemMode EM>
static bool PyAdvIsland_is_full_elem_ex(void **py_faces, size_t size, UMesh *umesh)
{
  assert(size > 0);
  assert(umesh != nullptr);
  assert(py_faces != nullptr);

  // std::println("\nPointer of py_faces: {:p}", static_cast<void *>(py_faces));

  Span<void *> faces = Span(py_faces, size);
  auto is_full_desel = [&]<SelectType ST>() -> bool {
    bool is_selected;
    for (void *py_face : faces) {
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
        CORNERS_ITER(crn, f)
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
    return is_full_desel.operator()<SelectType::InvalidSync>();
  }
  else {
    if (USE_GENERIC_UV_SYNC) {
      return is_full_desel.operator()<SelectType::ValidSync>();
    }
    else {
      return is_full_desel.operator()<SelectType::NonSyncLegacy>();
    }
  }
}

template<BMElemMode EM>
static bool PyAdvIsland_is_partial_elem_select_ex(void **py_faces, size_t size, UMesh *umesh)
{
  assert(size > 0);
  assert(umesh != nullptr);
  assert(py_faces != nullptr);

  Span<void *> faces = Span(py_faces, size);
  bool has_selected = false;
  bool has_unselected = false;

  auto is_full_desel = [&]<SelectType ST>() -> bool {
    bool is_selected;
    for (void *py_face : faces) {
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
        CORNERS_ITER(crn, f)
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
    return is_full_desel.operator()<SelectType::InvalidSync>();
  }
  else {
    if (USE_GENERIC_UV_SYNC) {
      return is_full_desel.operator()<SelectType::ValidSync>();
    }
    else {
      return is_full_desel.operator()<SelectType::NonSyncLegacy>();
    }
  }
}

template<bool use_pivot = true>
bool PyAdvIsland_rotate_ex(void **py_faces,
                           size_t size,
                           UMesh *umesh,
                           float angle,
                           [[maybe_unused]] float2 pivot,
                           float aspect)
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

  Span<void *> faces = Span(py_faces, size);
  int uv = umesh->uv;

  [[maybe_unused]] float2 diff = {};
  if (aspect > 1.0f) {
    if constexpr (use_pivot) {
      diff = pivot - (pivot * rot_matrix);
    }

    for (void *py_face : faces) {
      BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
      CORNERS_ITER(crn, f)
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
      CORNERS_ITER(crn, f)
      {
        float2 &co = get_uv_co(crn, uv);
        co = (rot_matrix * co) + diff;
      }
    }
  }

  return true;
}

extern "C" {

/* Full Selected. */
DLL_EXPORT bool PyAdvIsland_is_full_face_selected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<true, BMElemMode::Face>(py_faces, size, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_edge_selected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<true, BMElemMode::Edge>(py_faces, size, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_vert_selected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<true, BMElemMode::Vert>(py_faces, size, umesh);
}

/* Full Deselected. */
DLL_EXPORT bool PyAdvIsland_is_full_face_deselected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<false, BMElemMode::Face>(py_faces, size, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_edge_deselected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<false, BMElemMode::Edge>(py_faces, size, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_full_vert_deselected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_full_elem_ex<false, BMElemMode::Vert>(py_faces, size, umesh);
}

/* Partial Selected*/
DLL_EXPORT bool PyAdvIsland_is_partial_face_selected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_partial_elem_select_ex<BMElemMode::Face>(py_faces, size, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_partial_edge_selected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_partial_elem_select_ex<BMElemMode::Edge>(py_faces, size, umesh);
}
DLL_EXPORT bool PyAdvIsland_is_partial_vert_selected(void **py_faces, size_t size, UMesh *umesh)
{
  return PyAdvIsland_is_partial_elem_select_ex<BMElemMode::Vert>(py_faces, size, umesh);
}

DLL_EXPORT BBox PyAdvIsland_calc_bbox(void **py_faces, size_t size, UMesh *umesh)
{
  Span<void *> faces = Span(py_faces, size);

  BBox bb = {};
  int uv = umesh->uv;
  assert(!bb.is_valid());

  for (void *py_face : faces) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    CORNERS_ITER(crn, f)
    {
      float2 co = get_uv_co(crn, uv);
      // assert(co != float2(0.0f, 0.0f));
      bb.add(co);
    }
  }
  assert(bb.is_valid());
  return bb;
}

DLL_EXPORT bool PyAdvIsland_move(void **py_faces, size_t size, UMesh *umesh, float2 delta)
{
  if (univ::vec_isclose_to_zero(delta)) {
    return false;
  }

  Span<void *> faces = Span(py_faces, size);
  int uv = umesh->uv;

  for (void *py_face : faces) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co += delta;
    }
  }
  return true;
}

DLL_EXPORT bool PyAdvIsland_rotate(
    void **py_faces, size_t size, UMesh *umesh, float angle, float2 pivot, float aspect)
{
  return PyAdvIsland_rotate_ex<true>(py_faces, size, umesh, angle, pivot, aspect);
}

DLL_EXPORT bool PyAdvIsland_rotate_simple(
    void **py_faces, size_t size, UMesh *umesh, float angle, float aspect)
{
  return PyAdvIsland_rotate_ex<false>(py_faces, size, umesh, angle, float2{}, aspect);
}

DLL_EXPORT bool PyAdvIsland_scale(
    void **py_faces, size_t size, UMesh *umesh, float2 scale, float2 pivot)
{
  if (univ::vec_isclose_to_uniform(scale)) {
    return false;
  }

  float2 diff = pivot - pivot * scale;

  Span<void *> faces = Span(py_faces, size);
  int uv = umesh->uv;

  for (void *py_face : faces) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co = co * scale + diff;
    }
  }
  return true;
}

DLL_EXPORT bool PyAdvIsland_scale_simple(void **py_faces, size_t size, UMesh *umesh, float2 scale)
{
  if (univ::vec_isclose_to_uniform(scale)) {
    return false;
  }

  Span<void *> faces = Span(py_faces, size);
  int uv = umesh->uv;

  for (void *py_face : faces) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co *= scale;
    }
  }
  return true;
}

DLL_EXPORT bool PyAdvIsland_scale_with_move(
    void **py_faces, size_t size, UMesh *umesh, float2 scale, float2 delta, float2 pivot)
{
  if (univ::vec_isclose_to_uniform(scale) and univ::vec_isclose_to_zero(delta)) {
    return false;
  }

  float2 diff = pivot - pivot * scale;
  diff += delta;

  Span<void *> faces = Span(py_faces, size);
  int uv = umesh->uv;

  for (void *py_face : faces) {
    BMFace *f = get_elem_from_py_elem<BMFace>(py_face);
    CORNERS_ITER(crn, f)
    {
      float2 &co = get_uv_co(crn, uv);
      co = co * scale + diff;
    }
  }
  return true;
}

}; /* `extern C` */
