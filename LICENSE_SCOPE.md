# Licensing and data reuse

This repository contains both software and research artifacts. The
[MIT License](LICENSE) (SPDX identifier `MIT`) applies to the original
Orbital MoE software and associated software documentation, to the extent
that the Orbital MoE contributors hold the rights to license them. The
software license is not a blanket license for every file in the repository.

| Material | Scope |
| --- | --- |
| Original simulator, trace-extraction, analysis, plotting, reproduction and test code; shell and batch scripts; original software configuration/workflow files and software documentation | MIT |
| Fixed routing bank (`simulator/data/mixtral_traces.jsonl`) and trace-derived inputs or extracts | Not licensed under the repository's MIT License; applicable upstream rights and other terms remain in force |
| Recorded simulation inputs, experiment records, numerical results, expected tables/figure data and rendered figures | Research artifacts outside the MIT grant; no separate unrestricted reuse or redistribution license is asserted by this release |
| The accompanying paper and its published text or artwork | Not covered by the software license; applicable author and publisher rights are unaffected |
| Third-party dependencies, datasets and models | Their own terms; no relicensing or implied endorsement |

The [data-source documentation](DATA_SOURCES.md) identifies the upstream
sources, the fixed bank's contents and provenance limitations, and the
conditions under which the included evidence can be used. The upstream
Alpaca dataset is identified as CC BY-NC 4.0 and the recorded Mixtral
checkpoint as Apache 2.0. These facts do not by themselves determine all
rights in the derived trace bank or generated token IDs.

The data and figures are supplied for noncommercial scholarly
reproducibility. Users must comply with applicable upstream terms and obtain
any additional permissions needed for reuse or redistribution. Nothing in
this notice restricts rights independently granted by an upstream license,
applicable exception, or other valid permission.

Please cite the accompanying research and identify the version or commit
used; see [CITATION.cff](CITATION.cff).
