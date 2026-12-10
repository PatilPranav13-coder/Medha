# Medha coding pool review and readiness baseline

Catalogue under review at [PR #37’s pinned version](https://github.com/PatilPranav13-coder/Medha/blob/2847153956d66e1d12edf432e58de5940154ad62/data-pools/coding/SOURCES.json). This is a metadata and licence-evidence review. The Data Factory requires a human-reviewed manifest for source rights and human, factuality, safety, and isolated-execution checks for eligible instruction records. At review, the approved and holdout store URIs were unset and no reviewed shard manifest was available.

## Review queue

| Catalogue entry | Evidence and disposition |
| --- | --- |
| NVIDIA OpenCodeInstruct | The dataset card declares CC BY 4.0 at revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`. Prioritize a bounded instruction cohort after verifying the origin of selected prompts, attribution, evaluation overlap, and executable answers. [Dataset card](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d) |
| The Stack / StarCoderData | The dataset is gated at revision `9fc30b578cedaec69e47302df72cf00feed7c8c4`. Access terms, per-file lineage and opt-outs are prerequisites. [Dataset card](https://huggingface.co/datasets/bigcode/starcoderdata/tree/9fc30b578cedaec69e47302df72cf00feed7c8c4) |
| SWE-smith | The wrapper reports MIT at revision `ea6d7173829c7ec8fa16c22055699ff2e9188091`. Review chosen task repositories individually, then replay patches at their base commits in isolation. [Dataset card](https://huggingface.co/datasets/SWE-bench/SWE-smith/tree/ea6d7173829c7ec8fa16c22055699ff2e9188091) |
| CodeSearchNet | The dataset reports a custom licence status at revision `bd0cf261e357a3eb5c8fba490d23ec1a1cd59555`. Preserve upstream repository and per-language source rights and keep official test material out of training. [Dataset card](https://huggingface.co/datasets/code-search-net/code_search_net/tree/bd0cf261e357a3eb5c8fba490d23ec1a1cd59555) |
| Stack Exchange dump | Contribution dates affect the applicable CC BY-SA version. Keep this cohort separate until dated attribution and intended use are reviewed. [Licensing terms](https://stackoverflow.com/help/licensing) |
| GitHub public repositories | Use as discovery. Pin and review each repository and file. [Repository licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) |
| Hugging Face datasets | Use as discovery. Each selected dataset needs a pinned revision and separate data and upstream-rights evidence. [Dataset catalogue](https://huggingface.co/datasets) |
| Free Programming Books | The index declares CC BY 4.0. Follow the individual title’s terms and verify any distinct permissions for code and prose. [Index repository](https://github.com/EbookFoundation/free-programming-books) |
| Think Python | The linked third edition states noncommercial/share-alike terms. Hold it outside the general pool pending separate clearance. [Publisher](https://greenteapress.com/wp/think-python-3rd-edition/) |
| Think Java | The linked second edition states CC BY-NC-SA 4.0. Hold it outside the general pool pending separate clearance. [Publisher](https://greenteapress.com/wp/think-java-2e/) |
| Official Python documentation | Code examples from Python 3.8.6 onward are described as dual-licensed under PSF v2 and Zero-Clause BSD, with distinct terms possible for incorporated material. The proposed first cohort below is limited to two files for individual review. [License](https://docs.python.org/3/license.html) |
| Official Rust Book | The repository contains MIT and Apache licence files at revision `c976903459e37407cfa6964530ea3469957b3549`. Confirm applicability to selected listings and retain relevant notices before acquisition. [Pinned repository](https://github.com/rust-lang/book/tree/c976903459e37407cfa6964530ea3469957b3549) |
| OWASP | The catalogue entry is an organization link. Select an actual publication or project, pin it, and review its exact rights and intended defensive use. [OWASP](https://owasp.org/) |
| NIST SARD | The portal is a collection of suites. It needs a named suite/version and verified terms before using selected defensive examples. [SARD](https://samate.nist.gov/SARD/) |
| MITRE CWE | Use the taxonomy as classification metadata only after the reviewer confirms reuse and attribution at a specific version. [Terms of use](https://cwe.mitre.org/about/termsofuse.html) |

### First review packet

Candidate for a bounded raw-code shard from CPython v3.14.2, Git commit `df793163d5821791d4e7caf88885a2c11a107986`. The two file IDs were checked through the repository metadata API. The proposed scope covers documentation code only.

| File | Git blob SHA |
| --- | --- |
| `Doc/includes/diff.py` | `001619f5f83fc084cb9c43bd60a588f83ce6c647` |
| `Doc/includes/tzinfo_examples.py` | `1fa6e615e46a7634105d2b722b1eb5166a2cd369` |

The reviewer must record the approved file scope, applicable licence, evidence URL, attribution, intended training use, and opt-out decision in the [Data Factory source manifest](MEDHA_SOFTWARE_ENGINEERING_FACTORY.md). After approval, acquisition should verify these blob IDs, scan and deduplicate content, preserve the repository split, and publish an immutable approved manifest with shard checksums. This raw-code cohort alone cannot supply six-skill supervised examples. The instruction, repair and Medha-trajectory cohorts need separate task review and replay.

## Current checkpoint baseline

The existing native CPU checkpoint was evaluated on two compact Python diagnostics per skill. The code and patch checks use a restricted AST evaluator. Testing tasks require a valid counterexample. Repository tasks require the expected file and function. Agent tasks require an actual read through an allowlisted fixture tool and a correct answer based on the returned value.

The checkpoint passed **0/12**, with both prompts evaluated for each of the six skills and no context-budget skips. Neither agent case produced a valid tool call. This is a diagnostic baseline for the small experimental checkpoint. It does not measure a trained six-skill model or a production service.

To repeat with a local native checkpoint:

```sh
python -m medha_local_llm.coding_readiness --checkpoint /path/to/native.pt --out /tmp/medha-coding-readiness.json
```

[Case-level outputs and checkpoint digest](../evals/capability/coding_readiness_cpu.json)
