// Prints libstdc++ random numbers for the parity test of spire.rng (test-only).
//   random_probe SEED  -> raw mt19937, canonical, uniform_real(-2,3), normal(1,2) x5, uniform_int(0,W)
#include <cstdio>
#include <cstdlib>
#include <random>
int main(int argc, char **argv) {
  unsigned long seed = std::strtoul(argv[1], nullptr, 10);
  std::mt19937 g; g.seed(seed);
  for (int i = 0; i < 5; i++) std::printf("raw %u\n", (unsigned)g());
  for (int i = 0; i < 3; i++) std::printf("can %.17g\n", std::generate_canonical<double, 53>(g));
  for (int i = 0; i < 3; i++) { std::uniform_real_distribution<double> d(-2, 3); std::printf("uni %.17g\n", d(g)); }
  std::normal_distribution<double> n(1, 2);
  for (int i = 0; i < 5; i++) std::printf("nor %.17g\n", n(g));
  for (int w : {0, 1, 7, 76, 1000, 65535}) {
    std::uniform_int_distribution<int> d(0, w);
    for (int i = 0; i < 3; i++) std::printf("int %d\n", d(g));
  }
  return 0;
}
