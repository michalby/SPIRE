// Compiles the optional CGAL shim (cargo feature `cgal`; needs the CGAL headers, GMP and MPFR).
// CGAL_INCLUDE_DIR / CGAL_LIB_DIR add header and library paths (e.g. Homebrew: $(brew --prefix)/include, /lib).
fn main() {
    println!("cargo:rerun-if-changed=cgal/afsr.cpp");
    #[cfg(feature = "cgal")]
    {
        let mut b = cc::Build::new();
        b.cpp(true)
            .file("cgal/afsr.cpp")
            .define("CGAL_USE_GMPXX", "1")
            .define("NDEBUG", None)
            .flag("-std=gnu++17") // CGAL 6 (Homebrew) needs C++17
            .flag("-frounding-math")
            .flag("-ffp-contract=off")
            .opt_level(3)
            .warnings(false);
        if let Ok(inc) = std::env::var("CGAL_INCLUDE_DIR") {
            b.include(inc);
        }
        b.compile("spire_afsr");
        if let Ok(lib) = std::env::var("CGAL_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib}");
        }
        println!("cargo:rerun-if-env-changed=CGAL_INCLUDE_DIR");
        println!("cargo:rerun-if-env-changed=CGAL_LIB_DIR");
        for lib in ["gmpxx", "mpfr", "gmp"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
