<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/axolotl

## What matters

- Review RESMP-DEV/axolotl as the source of truth for the Axolotl fine-tuning framework and its config-driven training runs.
- Every training run is defined by a single YAML file; features are toggled through YAML, not code changes.
- `src/axolotl/prompt_strategies/` maps each dataset `type:` value to a function.
- All config validation runs through Pydantic schemas in `src/axolotl/utils/schemas/`, with `AxolotlInputConfig` in `config.py`.
- The `plugins:` config list loads integration modules; trainer behavior composes through mixins in `core/trainers/mixins/`.
- One YAML configuration covers dataset preprocessing, training, evaluation, quantization and inference.

## Blocking

- A change that adds a config key without extending `src/axolotl/utils/schemas/config.py`.
- A change that adds a dataset `type:` value without a matching function in `src/axolotl/prompt_strategies/`.
- A change that hardcodes a feature toggle in code instead of the YAML configuration.
- A change that adds an integration module without registering it through the `plugins:` config list.
- A change to trainer behavior that bypasses the mixin layout under `core/trainers/mixins/`.

## Accepted

- Do not flag a feature that exists only as YAML configuration; `AGENTS.md` makes the framework config-driven and toggles features through YAML, not code changes.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `axolotl preprocess config.yaml --debug` passes on the change and shows tokenized samples and label masking, with its exit code in the PR body.
- `axolotl config-schema` passes on the change, with its exit code in the PR body.
