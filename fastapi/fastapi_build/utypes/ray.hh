/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "BLI_set.hh"
#include "island.hh"
#include "umesh.hh"

using namespace blender;
struct CrnEdgeHit {
  float2 point = {};
  float min_dist = 1e38f;
  BMLoop *crn = nullptr;
  UMesh *umesh = nullptr;

  /* Indexes need for get py obj. */
  int face_idx = -1;
  int crn_idx = -1;

  const bool find_nearest_crn_by_visible_faces(UMesh *umesh);
  AdvIsland calc_island(const bool with_seams);
};

AdvIsland CrnEdgeHit::calc_island(const bool with_seams = true)
{
  assert(this->crn != nullptr && "Not found picked corner");
  Set<BMFace *> visited_faces;
  visited_faces.add(this->crn->f);
  int uv = umesh->uv;

  Vector<BMFace *, 32> stack;
  Vector<BMFace *, 32> parts_of_island;
  parts_of_island.append(this->crn->f);

  auto calc_island_ex = [&]<bool with_seams_, VisibleType VT>() {
    while (parts_of_island.size() != 0) {
      for (BMFace *f : parts_of_island) {
        FACE_CORNERS_ITER(crn, f)
        {
          if (is_boundary<VT>(crn, uv, umesh->sync)) {
            continue;
          }

          BMFace *ff = crn->radial_prev->f;
          if (!visited_faces.contains(ff)) {
            visited_faces.add(ff);
            stack.append(ff);
          }
        };
      }
      parts_of_island = stack;
      stack.clear();
    }
  };

  auto calc_island_with_seams_ex = [&]<bool with_seams_>() {
    if (this->umesh->is_full_face_selected()) {
      calc_island_ex.template operator()<with_seams_, VisibleType::FullSelected>();
    }
    else {
      if (umesh->sync) {
        calc_island_ex.template operator()<with_seams_, VisibleType::Sync>();
      }
      else {
        calc_island_ex.template operator()<with_seams_, VisibleType::NonSync>();
      }
    }
  };

  if (with_seams) {
    calc_island_with_seams_ex.template operator()<true>();
  }
  else {
    calc_island_with_seams_ex.template operator()<false>();
  }

  Vector<BMFace *> isl;
  isl.reserve(visited_faces.size());

  for (BMFace *ff : visited_faces) {
    isl.append_unchecked(ff);
  }
  return AdvIsland(isl, this->umesh);
}
