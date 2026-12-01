# Third-party source and license notices

This package contains an unchanged, pinned RTNeural/Eigen/JSON source subset selected as a walking simulation arithmetic reference. It is not a record of the dependencies installed on the physical robot. All original source-file copyright, SPDX, permission, disclaimer and attribution notices are retained byte-for-byte. This inventory does not assert legal completeness.

## RTNeural and borrowed xsimd code

RTNeural is BSD-3-Clause, copyright (c) 2020 jatinchowdhury18. Its complete original LICENSE is in `vendor.tar.gz` at `RTNeural/LICENSE`.

The source set also retains inactive xsimd backend files and `RTNeural/xsimd-legacy/algorithms/algorithms.hpp`. That borrowed header credits Johan Mabille, Sylvain Corlay, Wolf Vollprecht, Martin Renou, QuantStack and Serge Guelton, and references BSD-3-Clause terms. The matching original `RTNeural/modules/xsimd/LICENSE` is included from the already acquired pinned source archive. The complete xsimd library is not included or needed by the selected Eigen build.

## Eigen

Eigen headers are predominantly MPL-2.0. A complete canonical text, copied verbatim from the local ml_dtypes package, is provided in `licenses/MPL-2.0.txt`; its exact local provenance/hash is in `source_provenance.json`. The pinned upstream subtree did not include a standalone MPL text. The unchanged covered source is included in this package, with its original notices. See <https://www.mozilla.org/en-US/MPL/2.0/>.

`Core/arch/Default/BFloat16.h` contains Apache-2.0/TensorFlow attribution. `Half.h` also includes Fabian Giesen's permissive notice. Intel BLAS/LAPACKE headers retain complete BSD-style notices. `Geometry/AlignedBox.h` has an additional BSD notice. Ordering/sparse headers retain Colamd/SuperLU MIT-style notices. `IncompleteLUT.h` records explicit permission to relicense its historically SPARSKIT-derived material to MPL2. These per-file notices remain in the distributed source even for inactive paths.

## nlohmann/json

The original JSON 3.11.1 header identifies `SPDX-FileCopyrightText: 2013-2022 Niels Lohmann <https://nlohmann.me>` and `SPDX-License-Identifier: MIT`. The archive lacked a standalone JSON license file. `licenses/nlohmann-json-MIT.txt` therefore transparently assembles the two exact original header notice lines, a blank line, and unchanged generic MIT terms from the local sniffio package. It is an assembled notice/text companion, not a claimed upstream file. Exact component provenance is in `source_provenance.json`. See <https://opensource.org/license/mit>.

The JSON header also retains an Abseil Apache-2.0 source attribution in an inactive C++ compatibility branch, plus other embedded author notices including Evan Nemerson. A complete Apache-2.0 text is copied verbatim from the local absl_py package into `licenses/Apache-2.0.txt`; original JSON attribution remains unchanged. See <https://www.apache.org/licenses/LICENSE-2.0>. File-level notices control; this index is not a replacement for them.

## Monorepo context files

Four ROS acquisition-context files are excluded from this package's source archive. They are not RTNeural source and are not required by the direct native backend build. The original `neural_controller/package.xml` declares `TODO: License declaration`; their licensing is unresolved by the available evidence. Their original hashes and URLs remain in `source_provenance.json` as excluded acquisition context; no source-code payload from these four files is redistributed here. The original 459-file acquisition artifacts remain unchanged.

## Scope and distribution limits

The package preserves BSD/MIT notices and disclaimers and includes unchanged MPL-covered source. Apache and file-specific notices are retained. License texts acquired from other installed local packages are identified as such; they were not fetched from the pinned vendor tree. This artifact inventory is not a legal opinion or claim of exhaustive compliance. The wrapper's project license and the external policy weights' distribution terms are separate. No policy weights, compiled library, or claim of physical-robot equivalence is included.
