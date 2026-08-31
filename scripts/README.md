# Scripts

- `conditions/`: main Ref/NoRef prompt variants used to generate candidate SMILES.
- `embeddings/`: CrossDocked metadata preparation and frozen SMI-TED encoding.
- `ablations/`: random, retrieved, direct, no-Sense, and no-PoT comparisons.
- `evaluation/`: condition-quality and downstream result summaries.
- `validation/`: JSON and embedding health checks.
- `python/`: DrugFlow-compatible sample evaluation and metric post-processing.

All generated outputs default to ignored paths under `outputs/` or `artifacts/`.
See the root `README.md` for the supported LiFT execution chain.
