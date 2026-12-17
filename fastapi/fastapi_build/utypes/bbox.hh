/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"
#include <limits>

constexpr float inf = std::numeric_limits<float>::infinity();

using namespace blender;

struct BBox {
  float2 min = float2{inf, inf};
  float2 max = float2{-inf, -inf};

  static BBox calc_bbox(Vector<float2> &points);

  float2 left_upper();
  float2 right_bottom();

  void pad(const float2 &pad);
  void add(const float2 co);
  bool is_valid();

  Vector<float2> get_lines_draw_data();
  Vector<float2> get_tris_draw_data();
};

[[nodiscard]] inline BBox BBox::calc_bbox(Vector<float2> &points)
{
  float xmin = inf;
  float xmax = -inf;
  float ymin = inf;
  float ymax = -inf;
  for (float2 &co : points) {

    if (xmin > co.x)
      xmin = co.x;
    if (xmax < co.x)
      xmax = co.x;
    if (ymin > co.y)
      ymin = co.y;
    if (ymax < co.y)
      ymax = co.y;
  }
  return BBox{float2{xmin, ymin}, float2{xmax, ymax}};
}

inline float2 BBox::left_upper()
{
  return float2{this->min.x, this->max.y};
}

inline float2 BBox::right_bottom()
{
  return float2{this->max.x, this->min.y};
}

inline void BBox::pad(const float2 &pad)
{
  this->min.x -= pad[0];
  this->min.y -= pad[1];
  this->max.x += pad[0];
  this->max.y += pad[1];
}

inline Vector<float2> BBox::get_lines_draw_data()
{
  float2 lu = BBox::left_upper();
  float2 rb = BBox::right_bottom();
  return {min, lu, lu, max, max, rb, rb, min};
}

inline Vector<float2> BBox::get_tris_draw_data()
{
  float2 lu = BBox::left_upper();
  float2 rb = BBox::right_bottom();
  return {lu, min, rb, lu, rb, max};
}

inline void BBox::add(float2 co)
{
  if (this->min.x > co.x) {
    this->min.x = co.x;
  }
  if (this->max.x < co.x) {
    this->max.x = co.x;
  }
  if (this->min.y > co.y) {
    this->min.y = co.y;
  }
  if (this->max.y < co.y) {
    this->max.y = co.y;
  }
}
inline bool BBox::is_valid()
{
  return ((this->min.x <= this->max.x) and (this->min.y <= this->max.y));
}
