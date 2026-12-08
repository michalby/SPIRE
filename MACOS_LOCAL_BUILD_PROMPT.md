Build a native Apple Silicon (arm64) macOS release of SPIRE as a drag-and-drop .dmg.

Repository: https://github.com/michalby/SPIRE, branch `claude/determined-bell-z84e1h`.
Clone it (or `git fetch && git checkout claude/determined-bell-z84e1h` in an existing clone).

The branch already contains everything needed; the recipe is the GitHub Actions
workflow `.github/workflows/macos-dmg.yml` (it builds successfully on the Intel runner).
Follow its steps locally, in order, on this Mac:

1. `brew install qt@5 cgal gmp mpfr libpng boost` (install Homebrew first if missing; ask me before installing it).
2. Configure with CMake exactly as in the "Configure" step (C++17, `-DBLA_VENDOR=Apple`,
   `CMAKE_PREFIX_PATH` = `$(brew --prefix qt@5);$(brew --prefix)`), then build.
3. Run the "Bundle libraries into SPIRE.app" step: PlistBuddy keys, `macdeployqt`, ad-hoc `codesign`.
4. Run the "Check the bundle is self-contained" step and fix anything it reports.
5. Start `build/SPIRE.app` from Finder (`open build/SPIRE.app`) and confirm the window opens
   and a projection renders. Tell me if it doesn't.
6. Run the "Make the .dmg" step (staging folder with SPIRE.app, an /Applications symlink and
   `.github/macos/READ_ME_FIRST.txt`, then `hdiutil create ... -format UDZO`) and name the file
   `SPIRE-<short git sha>-macOS-arm64.dmg`.
7. Mount the .dmg, check it shows SPIRE + Applications, eject it, and tell me the file's path.

Don't commit build outputs. If you have to change source or build files to make it work,
commit them to the branch with a clear message and tell me what you changed.
