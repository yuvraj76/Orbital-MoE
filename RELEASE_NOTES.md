# Orbital MoE v1.0.0

Reproducibility package for the revised IEEE Network manuscript,
“Multi-Provider Orbital Mixture-of-Experts Inference: Architecture,
Challenges, and Opportunities”.

This release preserves the simulator and scientific evidence from the
initial repository snapshot
[`2c49b6f622c9a3d64e74418dfe29eccb9d647009`](https://github.com/yuvraj76/Orbital-MoE/commit/2c49b6f622c9a3d64e74418dfe29eccb9d647009).
The release-package changes are limited to licensing, source/data
attribution documentation, citation metadata, release notes and the
top-level SHA-256 manifest. No simulation algorithms, configuration
values, fixed traces, recorded results, expected numerical values or
figure files have changed. The underlying simulator and study manifests
remain unchanged.

## Contents and reproduction

- Six provider-selection policies, common provider-local execution,
  and validation tests.
- The 72 recorded routing templates, fixed simulation inputs, retained
  per-run results, detailed records for the documented cohorts,
  and statistical reproduction scripts.
- Paper table/figure generation and the
  [execution pseudocode](docs/PSEUDOCODE.md).

On Linux with CPython 3.12, from a clean checkout:

~~~bash
python3 -B verify_package.py --strict
python3 -B reproduce_paper.py --output ../orbital-v1-numbers --smoke
~~~

The numerical check recomputes results from retained records and checks
them against the expected values. The smoke check also runs one isolated
request under each of the six policies; it does not rerun every full
arrival stream. See [reproduction guide](docs/REPRODUCIBILITY.md) for
fresh full-stream simulation and [validation](docs/VALIDATION.md) for
the analytical and regression tests.

## License and citation

Original software and associated software documentation: MIT. The
research artifacts are outside this grant; see
[licensing scope](LICENSE_SCOPE.md) and [data sources](DATA_SOURCES.md).
Please cite the accompanying paper and record the tag or commit used
([citation metadata](CITATION.cff)).
