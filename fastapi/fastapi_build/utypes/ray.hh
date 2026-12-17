/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "umesh.hh"

struct CrnEdgeHit {
  float2 point = {};
  float min_dist = 1e38f;
  BMLoop *crn = nullptr;
  UMesh *umesh = nullptr;

  /* Indexes need for get py obj. */
  int face_idx = -1;
  int crn_idx = -1;

  const bool find_nearest_crn_by_visible_faces(UMesh *umesh);
};
