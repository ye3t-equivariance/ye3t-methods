# Native CPU evaluators

This directory contains the standalone YE3T CPU evaluator and C ABI used by
the ASE adapters. It supports ordinary YACE density models, tagged models, and
tagged models with an ordinary YACE backbone. These native sources derive from
the YE3T LAMMPS evaluator and keep their source license headers.

The native sources are covered by the GNU General Public License provided in
[LICENSE](LICENSE). The Python package's root BSD 3-Clause license does not
replace the license on these native files.

With `ye3t` already installed, CMake 3.20+, and a C++17 compiler,
`python -m pip install --no-build-isolation .` builds this library into the
installed package. The build reads runtime C++ source from installed `ye3t`;
set `YE3T_RUNTIME_SOURCE` to a checkout if needed. Set
`YE3T_METHODS_BUILD_NATIVE=0` during pip installation to skip the native build
and install the Python evaluators only. Set
`YE3T_METHODS_BUILD_NATIVE=ase` during pip installation, or
`YE3T_ASE_ONLY=ON` for CMake, to build only ordinary-density and tagged ASE
evaluation. Model loading still uses bundled yaml-cpp in that configuration.

For a separate CMake build:

```sh
cmake -S native -B ../build-ye3t-methods-native \
  -DYE3T_RUNTIME_SOURCE=/path/to/ye3t
cmake --build ../build-ye3t-methods-native --parallel
```

The build includes a static yaml-cpp 0.8.0 library from `third_party/yaml-cpp`
(MIT license in its `LICENSE` file), so no system yaml-cpp installation or
download is needed. The tagged and lifted JSON model loaders use it as well
as the YACE loader. Set `YE3T_USE_SYSTEM_YAML_CPP=ON` to use an installed
yaml-cpp package instead. The output is
`../build-ye3t-methods-native/libye3t_tagged_c_api.so` on Linux. Set
`YE3T_NATIVE_CPU=ON` to use host CPU instructions, or `YE3T_ENABLE_IPO=ON` for
interprocedural optimization. The build requires C++17; it does
not require LAMMPS.

Tagged V3/V4 exports containing `occurrence_support` require the updated native
library. It uses compiler-provided distinct-occurrence counts to skip exactly
absent feature contributions and their derivatives. Rebuild after updating
Methods; an older library rejects the extended source certificate. Load and
re-export older models through the Python model interface to add this metadata.
The paired LAMMPS CPU changes and qualification are recorded in
`ye3t-lammps/doc/occurrence_support_20261113.md` in the workspace. The existing
GPL source headers and bundled third-party licenses continue to apply.
