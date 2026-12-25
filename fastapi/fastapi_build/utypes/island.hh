/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "umesh.hh"
#include <generator>

struct IslandBase {
  template<bool with_seams, bool non_manifold>
  static auto calc_iter_ex(UMesh *umesh) -> std::generator<Vector<BMFace *>>;
  // template<bool with_seams> std::generator<Vector<BMFace *>> calc_iter_ex(UMesh *umesh);
};
