// CGAL surface area of one membrane, as surface_projection::compute_surface_area does it with USE_CGAL
// (src/surface_projection.cpp: the Perimeter functor and the area loop are copied unchanged).
// The caller passes the already jittered points. Built only with the cargo feature `cgal`.
//
// One change: CGAL returns the facets in an order (and orientation) that depends on heap addresses, so the
// C++ sum varies in the last bits from run to run. The triangles are summed here in a canonical order (each
// facet's indices sorted, then the facets sorted; the area does not depend on orientation). Rarely, ties in
// the advancing front make CGAL choose a different triangulation (Σ⁺ rods: up to 4e-3); that remains, as in
// the C++, where only the identical heap layout of every fresh process hides it.
#include <CGAL/Simple_cartesian.h>
#include <CGAL/Advancing_front_surface_reconstruction.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <vector>

namespace {

struct Perimeter {
  double bound;

  Perimeter(double bound) : bound(bound) {}

  template <typename AdvancingFront, typename Cell_handle>
  double operator()(const AdvancingFront& adv, Cell_handle& c, const int& index) const {
    if (bound == 0) {
      return adv.smallest_radius_delaunay_sphere(c, index);
    }
    double d = 0;
    d = sqrt(squared_distance(c->vertex((index + 1) % 4)->point(), c->vertex((index + 2) % 4)->point()));
    if (d > bound) return adv.infinity();
    d += sqrt(squared_distance(c->vertex((index + 2) % 4)->point(), c->vertex((index + 3) % 4)->point()));
    if (d > bound) return adv.infinity();
    d += sqrt(squared_distance(c->vertex((index + 1) % 4)->point(), c->vertex((index + 3) % 4)->point()));
    if (d > bound) return adv.infinity();
    return adv.smallest_radius_delaunay_sphere(c, index);
  }
};

typedef CGAL::Simple_cartesian<double> K;
typedef K::Point_3 Point_3;
typedef K::Vector_3 Vector_3;
typedef std::array<std::size_t, 3> Facet;

}  // namespace

// Returns the area (NaN if CGAL threw); `n_facets` receives the number of triangles.
extern "C" double spire_afsr_area(const double* xyz, std::size_t n, double bound, std::size_t* n_facets) {
  try {
    std::vector<Point_3> pts;
    pts.reserve(n);
    for (std::size_t i = 0; i < n; i++) pts.push_back(Point_3(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]));
    std::vector<Facet> facets;
    Perimeter perimeter(bound);
    CGAL::advancing_front_surface_reconstruction(pts.begin(), pts.end(), std::back_inserter(facets), perimeter);
    for (auto& f : facets) {
      std::sort(f.begin(), f.end());
    }
    std::sort(facets.begin(), facets.end());
    double total_area = 0;
    for (auto it : facets) {
      Vector_3 ab = pts.at(it[0]) - pts.at(it[1]);
      Vector_3 ac = pts.at(it[0]) - pts.at(it[2]);
      Vector_3 cross = CGAL::cross_product(ab, ac);
      double area = 0.5 * sqrt(cross.squared_length());
      total_area += area;
    }
    *n_facets = facets.size();
    return total_area;
  } catch (...) {
    *n_facets = 0;
    return std::nan("");
  }
}
