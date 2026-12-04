#include <unordered_set>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char**argv){
  if (argc>1 && argv[1][0]=='t') { // rehash table: n_elt at which insertion rehashes, new bucket count
    std::__detail::_Prime_rehash_policy pol;
    size_t nb = 1;
    for (size_t n = 0; n < (size_t(1)<<32); n++) {
      auto r = pol._M_need_rehash(nb, n, 1);
      if (r.first) { std::printf("%zu %zu\n", n, r.second); nb = r.second; }
      if (n > 16 && !r.first) { // jump ahead: next rehash happens only once n+1 > next_resize ~ nb
        size_t nxt = nb > 2 ? nb - 2 : 0; if (nxt > n) n = nxt; }
    }
    return 0;
  }
  // read ints from stdin, insert, print iteration order
  std::unordered_set<int> s; int v;
  while (std::scanf("%d", &v) == 1) s.insert(v);
  for (int x : s) std::printf("%d\n", x);
  std::fprintf(stderr, "buckets %zu\n", s.bucket_count());
}
