SPIRE - Structure Projection Image Recognition Environment
==========================================================

INSTALL
  Drag "SPIRE" onto the "Applications" folder in this window.

FIRST START
  SPIRE is not signed with an Apple Developer certificate, so macOS
  blocks it the first time ("Apple could not verify ...").

  macOS 15 (Sequoia) and newer:
    1. Double-click SPIRE in Applications. Click "Done" in the warning.
    2. Open System Settings > Privacy & Security, scroll down and
       click "Open Anyway" next to the message about SPIRE.
    3. Confirm with "Open Anyway" and your password.

  macOS 14 (Sonoma) and older:
    Right-click (or Control-click) SPIRE in Applications, choose
    "Open", then click "Open" in the dialog.

  You only need to do this once.

WHICH FILE?
  ...-arm64.dmg   Macs with Apple Silicon (M1, M2, M3, M4, ...)
  ...-x86_64.dmg  Macs with an Intel processor
  (Apple menu > About This Mac shows "Chip: Apple M..." or "Processor: Intel")

SETTINGS
  The defaults come from global_settings.conf inside the app
  (SPIRE.app/Contents/Resources). A global_settings.conf in the
  folder SPIRE is started from takes precedence.

License: GPLv3. Source code: https://github.com/tohain/SPIRE
