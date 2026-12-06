// Runs src/img_manip.cpp with a fixed seed, for the parity test of spire.imaging (test-only).
// img_manip.cpp seeds from the clock; make_random_golden.py compiles a copy in which that expression is
// replaced by `spire_probe_seed` (the source itself is not changed).
//   imaging_probe SEED W H  -> reads W*H bytes from stdin; writes, one line each, the results of
//   blur(1), blur(2), noise(40), add_grains(3,2,20,5,200), create_grains(3,2,20,5,200), add_images(0.7,0.4), invert
#include <cstdio>
#include <cstdlib>
#include <vector>
unsigned long spire_probe_seed = 0;
#include "img_manip_seeded.cpp"
static void dump(const char *name, const unsigned char *p, unsigned n) {
  std::printf("%s", name);
  for (unsigned i = 0; i < n; i++) std::printf(" %u", p[i]);
  std::printf("\n");
}
int main(int argc, char **argv) {
  spire_probe_seed = std::strtoul(argv[1], nullptr, 10);
  unsigned w = std::atoi(argv[2]), h = std::atoi(argv[3]), n = w * h;
  std::vector<unsigned char> src(n);
  if (std::fread(src.data(), 1, n, stdin) != n) return 1;
  std::vector<unsigned char> a;
  a = src; image_manipulation::gaussian_blur(a.data(), w, h, 1); dump("blur1", a.data(), n);
  a = src; image_manipulation::gaussian_blur(a.data(), w, h, 2); dump("blur2", a.data(), n);
  a = src; image_manipulation::gaussian_noise(a.data(), w, h, 40); dump("noise", a.data(), n);
  a = src; image_manipulation::add_grains(a.data(), w, h, 3, 2, 20, 5, 200); dump("add_grains", a.data(), n);
  unsigned char *g = image_manipulation::create_grains(w, h, 3, 2, 20, 5, 200); dump("create_grains", g, n);
  std::vector<unsigned char> d(n);
  image_manipulation::add_images(src.data(), g, 0.7, 0.4, w, h, d.data()); dump("add_images", d.data(), n);
  delete[] g;
  a = src; image_manipulation::invert(a.data(), w, h); dump("invert", a.data(), n);
  return 0;
}
