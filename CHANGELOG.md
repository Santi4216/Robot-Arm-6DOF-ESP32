# Changelog

## 1.0.0

English-language release of the lab project.

- All code, comments, GUI text and documentation translated to English.
- Serial commands renamed: `MOV` -> `MOVE`, `GARRA` -> `GRIP`, `PARAR` -> `STOP`; replies `LISTO` -> `READY`, `FIN:BRAZO` -> `DONE:ARM`, `FIN:GARRA` -> `DONE:GRIP`, `PARADO` -> `STOPPED`, `AVISO` -> `WARN`, `ERROR:OCUPADO` -> `ERROR:BUSY`.
- Firmware header corrected: J6 is on GPIO 22 (as in the code), and J6 is enabled.
- LCD support made optional (`USE_LCD`, off by default) because its SCL pin is also the J6 servo pin.
- Modules renamed (`kinematics`, `trajectories`, `tasks`, `comm`, `urdf_model`, `gui`); URDF and meshes moved to `model/` with English names.
- Added automated tests, CI, documentation and license.
- `requirements.txt` pins `PyOpenGL<4` (PyOpenGL 4.0.0 froze the GUI's 3D view).
