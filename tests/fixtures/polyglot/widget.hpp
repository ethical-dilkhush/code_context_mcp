#pragma once
#include "base.hpp"

namespace ui {

// A widget.
class Widget : public Base, private Mixin<Widget> {
 public:
  Widget();
  void draw(int depth);
  int size() const { return compute_size(); }
};

void Widget::draw(int depth) {
  render(depth);
}

template <typename T>
T clamp(T value, T lo, T hi) {
  return std::max(lo, std::min(value, hi));
}

enum class Color { Red, Green };

}  // namespace ui
