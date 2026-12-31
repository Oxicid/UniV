
/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "ray.hh"
#include "BLI_math_geom.hh"
#include "BLI_set.hh"
#include "BLI_vector.hh"
#include "bmesh.hh"

#include "upython.hh"
#include <cassert>

constexpr float inf = std::numeric_limits<float>::infinity();

const bool CrnEdgeHit::find_nearest_crn_by_visible_faces(UMesh *umesh)
{
  auto find_nearest_ex = [&]<VisibleType VT, bool idx_is_dirt>() -> bool {
    float2 pt = this->point;
    float min_dist = this->min_dist;
    BMLoop *min_crn = nullptr;

    int uv = umesh->uv;
    int hit_face_idx = -1;
    [[maybe_unused]] int face_idx_iter = 0;

    UMESH_FACES_ITER(f, umesh)
    {
      if constexpr (idx_is_dirt) {
        face_idx_iter++;
      }

      if (!is_visible<VT>(f, umesh->sync)) {
        continue;
      }

      float2 v_prev = get_uv_co(f->l_first->prev, uv);
      FACE_CORNERS_ITER(crn, f)
      {
        float2 v_curr = get_uv_co(crn, uv);

        float dist = math::dist_squared_to_line_segment(pt, v_prev, v_curr);
        /* TODO: Prioritize flipped face. */
        if (dist < min_dist) {
          /* If the point is inside the face, we add it immediately, otherwise, we do nextafter
           * and check again for nearest. */
          if (BM_face_uv_point_inside_test(f, pt, uv)) {
            min_crn = crn;
            min_dist = dist;
            if constexpr (idx_is_dirt) {
              hit_face_idx = face_idx_iter;
            }
          }
          else {
            /*Adding dist after nextafter is necessary for the next for_each loop to “hook”
             * another edge (thus avoiding float point errors).*/
            dist = nextafter(dist, inf);
            if (dist < min_dist) {
              min_crn = crn;
              min_dist = dist;
              if constexpr (idx_is_dirt) {
                hit_face_idx = face_idx_iter;
              }
            }
          }
        }
        v_prev = v_curr;
      }
    }

    if (min_crn != nullptr) {
      this->crn = min_crn->prev;
      this->min_dist = min_dist;

      [[maybe_unused]] BMLoop *radial_prev = this->crn->radial_prev;

      if (!idx_is_dirt and BM_loop_uv_share_edge_check(this->crn, radial_prev, uv) and
          is_visible<VT>(radial_prev->f, umesh->sync))
      {
        if (BM_face_uv_point_inside_test(radial_prev->f, pt, uv)) {
          this->crn = radial_prev;
        }
      }
      else {
        /* Prioritize boundary edges where the point is inside the face, otherwise lower the
         * priority to find other boundary edges with the point inside the face. */
        if (BM_face_uv_point_inside_test(this->crn->f, pt, uv)) {
          this->min_dist = nextafter(min_dist, -inf);
        }
        else {
          this->min_dist = nextafter(min_dist, inf);
        }
      }

      if constexpr (!idx_is_dirt) {
        hit_face_idx = this->crn->f->head.index;
      }

      int hit_crn_idx = 0;
      FACE_CORNERS_ITER(crn_for_idx, this->crn->f)
      {
        if (crn_for_idx == this->crn) {
          break;
        }
        hit_crn_idx++;
      }

      this->face_idx = hit_face_idx;
      this->crn_idx = hit_crn_idx;
      this->umesh = umesh;
      return true;
    }
    return false;
  };

  /*
  Py_BM_Elem is taken from a pre-allocated array of py objects. Replacing the pointers makes this
  array invalid. The most reliable method is to store the elem index. However, the indices may
  be `dirty`, in that case, the face index is calculated using an increment within the loop.
  */
  auto find_nearest_idx_ex = [&]<bool idx_is_dirt>() -> bool {
    if (umesh->is_full_face_selected()) {
      return find_nearest_ex.template operator()<VisibleType::FullSelected, idx_is_dirt>();
    }
    else {
      if (umesh->sync) {
        return find_nearest_ex.template operator()<VisibleType::Sync, idx_is_dirt>();
      }
      else {
        return find_nearest_ex.template operator()<VisibleType::NonSync, idx_is_dirt>();
      }
    }
  };

  const bool is_dirt = bool(umesh->bm->elem_index_dirty & BM_FACE);
  if (is_dirt) {
    return find_nearest_idx_ex.template operator()<true>();
  }
  else {
    return find_nearest_idx_ex.template operator()<false>();
  }
};

extern "C" {

DLL_EXPORT bool CrnEdgeHit_find_nearest_crn_by_visible_faces(CrnEdgeHit *hit, UMesh *umesh)
{
  return hit->find_nearest_crn_by_visible_faces(umesh);
}

DLL_EXPORT void *PyCrnEdgeHit_calc_island(void *py_crn,
                                          UMesh *umesh,
                                          bool with_seams,
                                          int py_faces_offset)
{
  assert(umesh != nullptr);
  BMesh *bm = umesh->bm;

  CrnEdgeHit hit;
  hit.crn = get_elem_from_py_elem<BMLoop>(py_crn);
  hit.umesh = umesh;

  AdvIsland isl = hit.calc_island(with_seams);

  void *py_list = pyapi.List_New(isl.faces.size());
  int64_t i = 0;
  for (BMFace *f : isl.faces) {
    void *py_face = UPyBMFace_CreatePyObject(bm, f, py_faces_offset);
    pyapi.List_SetItem(py_list, i++, py_face);
  }
  return py_list;
}
}
