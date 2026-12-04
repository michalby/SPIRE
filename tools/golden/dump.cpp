// Golden-data harness (test-only). Links the original SPIRE sources unchanged and dumps
// internal arrays as raw little-endian files for the Python parity tests.
//
//   spire_golden case OUTDIR key=value ...
//   spire_golden edt  IN.i16 OUT.f32 nx ny nz px py pz periodic(0|1)
//   spire_golden kernel < "h k l" lines  (prints IML kernelLong(1,3,hkl,reduce=0): x0 x1 x2 y0 y1 y2,
//                                         x = kernel[0,2,4], y = kernel[1,3,5] as in compute_smallest_uc)
//
// case keys: type h k l uc_ab uc_c level | vol_prop width height thickness position
//            nx nz mem=d,w,d,w,... fill=0,1,0,... measure=vol,area,perc,perc_periodic,network,mrct
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include "surface_projection.hpp"

class golden_sp : public surface_projection {
public:
  explicit golden_sp(global_settings &g) : surface_projection(g) {}
  using surface_projection::A_dir;
  using surface_projection::A_rec;
  using surface_projection::alpha;
  using surface_projection::b1;
  using surface_projection::b2;
  using surface_projection::dx;
  using surface_projection::dy;
  using surface_projection::dz;
  using surface_projection::inv_a;
  using surface_projection::len_b1;
  using surface_projection::len_b2;
  using surface_projection::n_points_x;
  using surface_projection::n_points_y;
  using surface_projection::n_points_z;
  using surface_projection::uc_dim_in_orientation;
  using surface_projection::volumes;
  using surface_projection::surface_area;
  using surface_projection::percolation_thresholds;
  using surface_projection::max_pore_radius;
  using surface_projection::topological_network;
  using surface_projection::dt;
  using surface_projection::channel;
};

template <typename T>
static void dump(const std::string &fn, const std::vector<T> &v) {
  FILE *f = std::fopen(fn.c_str(), "wb");
  if (!f) { std::perror(fn.c_str()); std::exit(2); }
  if (!v.empty()) std::fwrite(v.data(), sizeof(T), v.size(), f);
  std::fclose(f);
}

static std::vector<double> parse_list(const std::string &s) {
  std::vector<double> out;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t c = s.find(',', pos);
    if (c == std::string::npos) c = s.size();
    if (c > pos) out.push_back(std::stod(s.substr(pos, c - pos)));
    pos = c + 1;
  }
  return out;
}

static void put(std::ofstream &o, const char *k, double v) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  o << k << "=" << buf << "\n";
}

static void put_vec(std::ofstream &o, const char *k, const std::vector<double> &v) {
  o << k << "=";
  for (size_t i = 0; i < v.size(); i++) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v[i]);
    o << (i ? "," : "") << buf;
  }
  o << "\n";
}

static int run_case(const std::string &outdir, int argc, char **argv) {
  std::map<std::string, std::string> kv;
  for (int i = 0; i < argc; i++) {
    std::string a = argv[i];
    size_t e = a.find('=');
    if (e == std::string::npos) { std::fprintf(stderr, "bad arg %s\n", argv[i]); return 2; }
    kv[a.substr(0, e)] = a.substr(e + 1);
  }
  auto has = [&](const char *k) { return kv.count(k) > 0; };
  auto num = [&](const char *k) { return std::stod(kv.at(k)); };

  // The real config file is deliberately not read: defaults (level_min_width = 0.05).
  global_settings gs("__no_config__");
  auto setup = [&](golden_sp &sp) {
    if (has("type")) sp.set_type(int(num("type")));
    if (has("uc_ab")) sp.set_uc_scale_ab(num("uc_ab"));
    if (has("uc_c")) sp.set_uc_scale_c(num("uc_c"));
    // set the non-zero Miller indices first, so a transient (0,0,0) never occurs
    for (int pass = 0; pass < 2; pass++) {
      for (const char *key : {"h", "k", "l"}) {
        if (!has(key) || ((int(num(key)) != 0) != (pass == 0))) continue;
        if (key[0] == 'h') sp.set_h(int(num(key)));
        if (key[0] == 'k') sp.set_k(int(num(key)));
        if (key[0] == 'l') sp.set_l(int(num(key)));
      }
    }
    if (has("width")) sp.set_slice_width(num("width"));
    if (has("height")) sp.set_slice_height(num("height"));
    if (has("thickness")) sp.set_slice_thickness(num("thickness"));
    if (has("position")) sp.set_slice_position(num("position"));
    if (has("mem")) sp.set_membranes(parse_list(kv.at("mem")));
    if (has("fill")) {
      std::vector<int> f;
      for (double d : parse_list(kv.at("fill"))) f.push_back(int(d));
      sp.set_channel_fill(f);
    }
    if (has("vol_prop")) sp.set_channel_vol_prop(num("vol_prop"));
    if (has("level")) sp.set_surface_level(num("level"));
    if (has("nx")) sp.set_n_points_x(int(num("nx")));
    if (has("nz")) sp.set_n_points_z(int(num("nz")));
    sp.update_geometry();
    sp.compute_projection();
  };
  golden_sp sp(gs);
  try {
    setup(sp);
  } catch (invalid_parameter_exception &e) {
    std::fprintf(stderr, "invalid_parameter_exception: %s\n", e.details().c_str());
    return 3;
  }

  dump(outdir + "/points.f32", sp.get_points());
  dump(outdir + "/grid.i16", sp.get_grid());
  dump(outdir + "/channel.i16", sp.get_channel());
  dump(outdir + "/dist2.f32", sp.get_distance_map());
  dump(outdir + "/projection.f32", sp.get_projection());
  const size_t npix = sp.get_projection().size();
  const char *variants[][2] = {{"img_lin", "LIN"}, {"img_log", "LOG"}};
  for (auto &v : variants) {
    for (int inv = 0; inv < 2; inv++) {
      unsigned char *img = sp.get_image(inv == 1, v[1]);
      dump(outdir + "/" + v[0] + (inv ? "_inv" : "") + ".u8", std::vector<unsigned char>(img, img + npix));
      delete[] img;
    }
  }
  sp.write_parameters(outdir + "/params.txt");

  std::ofstream o(outdir + "/scalars.txt");
  put(o, "theta", sp.get_theta());
  put(o, "phi", sp.get_phi());
  put(o, "alpha", sp.alpha);
  put(o, "len_b1", sp.len_b1);
  put(o, "len_b2", sp.len_b2);
  put_vec(o, "b1", std::vector<double>(sp.b1.begin(), sp.b1.end()));
  put_vec(o, "b2", std::vector<double>(sp.b2.begin(), sp.b2.end()));
  put_vec(o, "uc_dim_in_orientation", sp.uc_dim_in_orientation);
  put_vec(o, "a", sp.get_a());
  put_vec(o, "inv_a", sp.inv_a);
  put_vec(o, "L", sp.get_L());
  put(o, "surface_level", sp.get_surface_level());
  put(o, "n_points_x", sp.n_points_x);
  put(o, "n_points_y", sp.n_points_y);
  put(o, "n_points_z", sp.n_points_z);
  put(o, "dx", sp.dx);
  put(o, "dy", sp.dy);
  put(o, "dz", sp.dz);
  put_vec(o, "A_rec", {sp.A_rec.v[0], sp.A_rec.v[1], sp.A_rec.v[2], sp.A_rec.w[0], sp.A_rec.w[1],
                       sp.A_rec.w[2], sp.A_rec.z[0], sp.A_rec.z[1], sp.A_rec.z[2]});
  std::vector<double> mem = sp.get_membranes();
  put_vec(o, "membranes", mem);
  std::vector<int> fill = sp.get_channel_fill();
  put_vec(o, "channel_filled", std::vector<double>(fill.begin(), fill.end()));

  if (has("measure")) {
    // Same flow as sp_qt::update_measurements (qt_sp.cpp:527-578), on a fresh object per measurement:
    // update_geometry -> compute_projection -> merge_adjacent_channels -> measure.
    std::string m = "," + kv.at("measure") + ",";
    auto fresh = [&](golden_sp &s2) {
      setup(s2);
      s2.update_geometry();
      s2.compute_projection();
      s2.merge_adjacent_channels();
    };
    if (m.find(",vol,") != std::string::npos) {
      golden_sp s2(gs);
      fresh(s2);
      s2.compute_volume();
      put_vec(o, "volumes", s2.volumes);
    }
    if (m.find(",area,") != std::string::npos) {
      golden_sp s2(gs);
      fresh(s2);
      s2.compute_surface_area();
      put_vec(o, "surface_area", s2.surface_area);
    }
    for (int periodic = 0; periodic < 2; periodic++) {
      const char *tag = periodic ? ",perc_periodic," : ",perc,";
      if (m.find(tag) == std::string::npos) continue;
      golden_sp s2(gs);
      fresh(s2);
      s2.compute_percolation_threshold(periodic == 1);
      put_vec(o, periodic ? "perc_threshold_periodic" : "perc_threshold", s2.percolation_thresholds);
      put_vec(o, periodic ? "max_pore_radius_periodic" : "max_pore_radius", s2.max_pore_radius);
    }
    if (m.find(",network,") != std::string::npos) {
      // compute_channel_network (surface_projection.cpp:859-880) after the merge, as "Networks" does.
      // The skeletons are dumped in unordered_set iteration order (= print_topological_network order).
      golden_sp s2(gs);
      fresh(s2);
      s2.compute_channel_network();
      for (int w = 0; w < 2; w++) {
        std::vector<int> pts(s2.topological_network.at(w).begin(), s2.topological_network.at(w).end());
        dump(outdir + "/network" + std::to_string(w) + ".i32", pts);
      }
      put_vec(o, "min_channel_diameter", {s2.get_minimal_channel_diameter(0), s2.get_minimal_channel_diameter(1)});
      dump(outdir + "/network_channel.i16", s2.channel);
      dump(outdir + "/network_dist2.f32", s2.dt.get_distance_map());
      s2.print_topological_network(0, outdir + "/txt_network0.txt");
      s2.print_topological_network(1, outdir + "/txt_network1.txt");
      s2.print_channel_width_distribution(outdir + "/txt_width.txt");
      s2.print_channel_surface_points(1, outdir + "/txt_surface1.txt");
      s2.print_channel_surface_points(2, outdir + "/txt_surface2.txt");
      s2.print_grid(outdir + "/txt_grid.txt");
    }
    if (m.find(",mrct,") != std::string::npos) {
      // sp_qt::do_something (qt_sp.cpp:220-229): periodic EDT of the grid, then the transform.
      golden_sp s2(gs);
      setup(s2);
      s2.dt.set_parameters(s2.get_grid(), std::vector<unsigned int>{s2.n_points_x, s2.n_points_y, s2.n_points_z},
                           std::vector<double>{s2.dx, s2.dy, s2.dz}, true);
      s2.dt.compute_distance_map();
      s2.dt.compute_max_radius_covering();
      dump(outdir + "/mrct_dist2.f32", s2.dt.get_distance_map());
      dump(outdir + "/mrct.f32", s2.dt.get_max_radius_covering());
      s2.print_max_rad_transform_dist(outdir + "/txt_mrct.txt");
    }
  }
  return 0;
}

static int run_edt(int argc, char **argv) {
  if (argc != 9) { std::fprintf(stderr, "edt IN OUT nx ny nz px py pz periodic\n"); return 2; }
  unsigned nx = std::atoi(argv[2]), ny = std::atoi(argv[3]), nz = std::atoi(argv[4]);
  std::vector<short> grid(size_t(nx) * ny * nz);
  FILE *f = std::fopen(argv[0], "rb");
  if (!f || std::fread(grid.data(), sizeof(short), grid.size(), f) != grid.size()) { std::perror(argv[0]); return 2; }
  std::fclose(f);
  distance_transform<short> dt;
  dt.set_parameters(grid, std::vector<unsigned int>{nx, ny, nz},
                    std::vector<double>{std::atof(argv[5]), std::atof(argv[6]), std::atof(argv[7])},
                    std::atoi(argv[8]) != 0);
  dt.compute_distance_map();
  dump(argv[1], dt.get_distance_map());
  return 0;
}

static int run_kernel() {
  long h, k, l;
  while (std::scanf("%ld %ld %ld", &h, &k, &l) == 3) {
    long n[3] = {h, k, l};
    mpz_t *kernel;
    long dim = kernelLong(1, 3, n, &kernel, 0);
    if (dim != 2) { std::printf("x\n"); continue; }
    std::printf("%ld %ld %ld %ld %ld %ld\n", mpz_get_si(kernel[0]), mpz_get_si(kernel[2]), mpz_get_si(kernel[4]),
                mpz_get_si(kernel[1]), mpz_get_si(kernel[3]), mpz_get_si(kernel[5]));
    for (int i = 0; i < 6; i++) mpz_clear(kernel[i]);
    std::free(kernel);
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: spire_golden case|edt ...\n"); return 2; }
  std::string mode = argv[1];
  if (mode == "case" && argc >= 3) return run_case(argv[2], argc - 3, argv + 3);
  if (mode == "edt") return run_edt(argc - 2, argv + 2);
  if (mode == "kernel") return run_kernel();
  std::fprintf(stderr, "unknown mode\n");
  return 2;
}
