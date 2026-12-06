// Prints draw_slice_visualization(base, L) for the parity test of spire.gui.orientation_svg (test-only).
//   orientation_probe b0 .. b8 L0 L1 L2
#include <cstdio>
#include <cstdlib>
#include "slice_orientation_visualisation.hpp"
int main(int argc, char **argv) {
  if (argc != 13) return 1;
  std::vector<double> base(9), L(3);
  for (int i = 0; i < 9; i++) base[i] = std::strtod(argv[1 + i], nullptr);
  for (int i = 0; i < 3; i++) L[i] = std::strtod(argv[10 + i], nullptr);
  global_settings gs("no_such_file.conf");
  std::fputs(draw_slice_visualization(base, L, gs).c_str(), stdout);
  return 0;
}
