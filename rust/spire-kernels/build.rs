// Compiles the optional CGAL shim (cargo feature `cgal`; needs the CGAL headers, GMP and MPFR).
fn main() {
    println!("cargo:rerun-if-changed=cgal/afsr.cpp");
    #[cfg(feature = "cgal")]
    {
        let mut b = cc::Build::new();
        b.cpp(true)
            .file("cgal/afsr.cpp")
            .define("CGAL_USE_GMPXX", "1")
            .define("NDEBUG", None)
            .flag("-std=gnu++14")
            .flag("-frounding-math")
            .flag("-ffp-contract=off")
            .opt_level(3)
            .warnings(false);
        if let Ok(inc) = std::env::var("CGAL_INCLUDE_DIR") {
            b.include(inc);
        }
        b.compile("spire_afsr");
        for lib in ["gmpxx", "mpfr", "gmp"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
