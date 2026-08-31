# Third-party notices

LiFT is released under the MIT License. It builds on, or optionally uses, the
following external projects and datasets. Their terms remain applicable to the
corresponding components; this file is not a substitute for checking the
upstream licenses before redistribution.

| Component | Use in LiFT | Source / notice |
|---|---|---|
| DrugFlow | Flow-matching, GVP, data processing and evaluation backbone | [LPDI-EPFL/DrugFlow](https://github.com/LPDI-EPFL/DrugFlow), MIT License |
| CrossDocked2020 / processed CrossDocked | Training and test structures | Obtain from the original dataset release and follow its terms; LiFT does not relicense the raw dataset |
| SMI-TED | Frozen 768-dimensional molecular-language embeddings | [IBM materials](https://github.com/IBM/materials/tree/main/models/smi_ted) / [Hugging Face](https://huggingface.co/ibm-research/materials.smi-ted); download and follow the model's license |
| GNINA | Optional docking score evaluator | [gnina/gnina](https://github.com/gnina/gnina); install separately and follow its license |
| PoseBusters | Pose validity metrics | [PoseBusters](https://github.com/maabuu/posebusters) |
| ProLIF | Protein–ligand interaction metrics | [ProLIF](https://github.com/chemosim-lab/ProLIF) |
| RDKit | Chemistry parsing and descriptors | [RDKit](https://www.rdkit.org/) |

The repository contains small adapted utilities (including the SA-score
implementation) in the source tree. Preserve their headers when redistributing
the code. Do not publish API keys, private LLM responses, or third-party model
weights in the LiFT repository unless their respective terms explicitly allow
redistribution.
