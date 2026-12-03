# Scientific configurations and execution contracts

This directory stores schema definitions, historical experiment specifications, model examples and operational templates. These files explain configuration structure and preserve earlier designs. The current experiment consumes accepted external protocol, schema, data and condition manifests; it does not reconstruct its matrix by selecting an older YAML file from this directory.

The accepted design has six entity granularities, four predicate granularities and three extraction settings, with one fixed seed for each independent supervised condition. Exact model revisions and scientific choices are summarised in the [accepted configuration guide](../docs/accepted_study_configuration.md). Reference labels, class mappings and dataset contents are not model inputs. BioRED development supports its prescribed diagnostics and selection; BioRED test and BC8 remain held out.

The `schemas/`, `datasets/`, `models/` and `experiments/` directories include historical native-label and experiment contracts. Files for DrugProt, additional Qwen sizes, multiple seeds, alternative predicates and draft controls remain reproducible records; their presence is not inclusion in the formal matrix. The frozen current manifests govern which definitions are used.

The `execution/` and `resources/` templates describe disabled execution interfaces and resource approval structure. They are not valid execution authorisations. The [semantic preparation configuration](evaluation/semantic_preparation.json) preserves method identities and earlier preparation states; later accepted measurement receipts and the restricted semantic analysis govern what may be reported. Package metadata and example environments likewise do not replace the accepted actual runtime receipt.

Do not edit a frozen manifest to improve terminology. Use descriptive names in documentation while retaining exact configuration keys, hashes and compatibility identifiers. See the [repository map](../docs/repository_organisation.md) for current entry points and retained historical configuration identities.
