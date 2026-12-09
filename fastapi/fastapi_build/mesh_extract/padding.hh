/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "BLI_math_vector_types.hh"

#include "umesh.hh"

struct Padding2D {
  static void extract_data_padding_2d(UMesh *umesh,
                                      float pad,
                                      float2 *r_tris,
                                      int &r_tris_size,
                                      float2 *r_lines,
                                      int &r_lines_size);
};
