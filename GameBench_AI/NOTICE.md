# Third-party material and attribution

This customized package was created from files supplied by the user in `GameBench.zip`.

The supplied README describes the source project as **FPS Bottleneck Predictor (ML-Powered)** and points to a Streamlit deployment. The ZIP did not contain a `LICENSE` file or a clear license grant. A public GitHub repository is not automatically public-domain or unrestricted-use software.

Before submitting, publishing, or redistributing this adapted package:
1. Identify the exact original GitHub repository and author.
2. Read its current LICENSE and comply with its conditions.
3. If no license is provided, ask the author for permission to reuse and redistribute the code/model artifacts.
4. Credit the original author for inherited files and clearly describe your own changes.

Inherited files retained in this package:
- `assets/fps_model.pkl`
- `assets/game_encoder.pkl`
- `assets/model_columns.pkl`
- `assets/cpu_specs_lookup.csv`
- `assets/gpu_specs_lookup.csv`
- the two original notebooks, renamed with `_reference`.

New/modified work in this package:
- redesigned Streamlit application layout and styling;
- added a two-build comparison workflow;
- added searchable CPU/GPU hardware tables;
- improved path handling and model input construction;
- aligned resolution encoding with the supplied training notebook;
- added in-app model coverage and limitation disclosures;
- added setup documentation and this attribution notice.

Do not describe inherited model training or notebook work as your own.


Original live app URL supplied with the project: https://fps-bottleneck-predictor-ttjwzgmrzefpbmo4bj8nzc.streamlit.app/
