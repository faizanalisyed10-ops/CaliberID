# CaliberID contributor and agent guidance

## Scope and architecture

CaliberID is a Python 3.12 project for watch identification and related machine learning workflows. Use Python 3.12 for development, testing, and experiments. This document defines project requirements; it does not assert that any application component or security control already exists.

Keep responsibilities separate:

- Domain code defines watch identities, labels, metadata, and validation rules without depending on a user interface or storage implementation.
- Data code handles ingestion, validation, preprocessing, dataset manifests, and split generation.
- ML code handles feature extraction, training, evaluation, inference, and model artifact metadata.
- Application services coordinate use cases through explicit interfaces.
- Adapters provide local files, future databases, APIs, or user interfaces without embedding those concerns in domain or ML logic.
- Configuration, tests, experiments, and documentation remain distinct from application behavior.

Follow the repository's established layout when implementing these boundaries. Do not introduce a framework, service, database, or dependency solely to match this conceptual architecture. Keep current workflows local unless a task explicitly authorizes external services. Treat proposed components as planned until implemented and verified. Follow `docs/SECURITY.md` for local requirements and future security design.

## Coding standards

- Prefer small, cohesive modules, explicit interfaces, readable names, and straightforward control flow.
- Use type annotations for public interfaces and nontrivial data structures. Document units, shapes, label semantics, and assumptions where they affect correctness.
- Validate external inputs at system boundaries. Raise useful exceptions and preserve relevant context without exposing sensitive data.
- Avoid import-time side effects, hidden global state, hard-coded machine paths, and environment-specific behavior.
- Keep configuration separate from code. Never put credentials, private data, or secrets in source files, examples, logs, fixtures, or model metadata.
- Use deterministic ordering where order can affect outputs. Make randomness explicit and configurable.
- Reuse existing dependencies and tooling. Add dependencies only when needed for an authorized task, with compatible versions and reproducible dependency records.
- Keep changes focused. Update relevant documentation when behavior, configuration, data contracts, or workflows change.

## Testing and verification

- Use the project's existing test tools and documented commands. Do not claim a tool, check, or test suite exists without evidence.
- Cover meaningful domain rules, input validation, preprocessing, split generation, and inference contracts with fast automated tests.
- Use small synthetic or explicitly permitted fixtures. Tests must not require private datasets, production credentials, network access, or expensive model training by default.
- Test data leakage protections, including group separation, exact duplicates, and known near-duplicate relationships.
- Use integration tests for boundaries such as artifact persistence or service adapters when those components exist.
- For ML pipelines, verify schema, label mapping, tensor shapes, finite outputs, and artifact compatibility. Avoid brittle assertions that require one exact training score.
- Run checks appropriate to the change. Report the commands actually run, their outcomes, and any checks that could not be run. Distinguish automated tests, manual inspection, and unverified assumptions.

## Reproducible ML experiments

Each experiment must have an immutable or versioned record sufficient to reproduce and interpret it:

- A unique run identifier, purpose, timestamp, source revision, and any uncommitted changes.
- Python version, dependency versions or lockfile reference, hardware, accelerator/runtime details, and relevant environment settings.
- Dataset provenance, permitted use, manifest version or content hash, label definitions, preprocessing configuration, and split manifest.
- Random seeds for every applicable library, data loader, augmentation process, and split generator. Record deterministic settings and any remaining nondeterminism.
- Model architecture, pretrained weight source and version or checksum, hyperparameters, training budget, checkpoint selection rule, and stopping criteria.
- Metrics with definitions, units, aggregation rules, sample counts, evaluation protocol, and uncertainty or variability when available.
- References and checksums for resulting artifacts, evaluation outputs, and relevant logs, without secrets or private source data.

Use an explicit configuration for each run. Preserve the configuration and split manifest with the results. Do not overwrite previous runs or silently replace checkpoints. Separate exploratory experiments from reproducible evaluation. Record failed, interrupted, and incomplete runs accurately, including why results are unavailable. Claims of improvement must use comparable data, splits, metrics, and evaluation conditions.

## Watch-level train, validation, and test separation

- Group all data from the same physical watch into one partition. Multiple photographs, crops, frames, views, sessions, listings, scans, and derived or augmented samples of that watch must stay together.
- Establish stable watch identifiers and provenance before splitting. Resolve exact duplicates and known near duplicates before assigning partitions. If physical identity is uncertain, group conservatively or quarantine the data; document the limitation.
- Generate and persist group-based split manifests before training. Assert that watch identifiers and duplicate groups do not overlap across training, validation, and test partitions.
- Perform augmentation after splitting. Fit preprocessing statistics, learned transforms, feature selection, and resampling using training data only.
- Use validation data for tuning, checkpoint selection, calibration, and threshold selection. Keep test data out of all those decisions and out of prompt/example selection for any learned identification workflow.
- Evaluate on the held-out test partition only after the protocol and model selection are fixed. Record each test evaluation. If test results influence further development, disclose that use and establish a fresh holdout for an unbiased final claim.
- Define the identification task explicitly. For identifying known reference/model classes, labels may appear across partitions while physical watches remain separate. For claims about unseen references, models, collections, or sources, also hold out the corresponding groups and report that protocol separately.
- Report split counts by watch and image, class distributions, source distributions when available, and any exclusions or suspected leakage. If watch-level separation cannot be verified, do not describe the evaluation as leakage-free.

## Evidence and research integrity

- Never fabricate datasets, labels, experiment runs, metrics, benchmarks, citations, test outcomes, security controls, or application behavior.
- Clearly label synthetic examples, mock outputs, estimates, hypotheses, planned work, and unverified claims.
- Report only metrics produced by an identified evaluation run. Include the dataset/split, checkpoint, sample count, and protocol needed to interpret them.
- Do not present training or validation scores as held-out test performance. Do not omit failures, cherry-pick runs, or change an evaluation protocol silently.
- Preserve negative and inconclusive findings. Explain missing evidence and limitations plainly rather than filling gaps with plausible values.
- Treat model predictions as uncertain evidence. Do not claim that an image alone proves authenticity, ownership, provenance, condition, or monetary value.
