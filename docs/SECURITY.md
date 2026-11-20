# CaliberID security requirements and architecture

## Status and trust boundaries

CaliberID's current security scope is local-only development and experimentation on a trusted user's machine. The controls below are requirements, not a claim that they have been implemented or audited. Future architecture is a design baseline for work that introduces shared access, hosted services, persistent databases, external APIs, or user uploads.

Treat imported files, image metadata, datasets, model artifacts, external responses, and model outputs as untrusted. The operating-system account and filesystem permissions provide the current user boundary. A local process is not a sandbox against other code running as that same user.

## Current local-only requirements

- Run with ordinary user privileges and access only the files needed for the task.
- Keep services disabled unless needed. Bind any local server to loopback only; do not expose it through a LAN listener, public tunnel, or port forwarding by default.
- Do not imply that loopback binding provides authentication. If an HTTP interface exists, validate host/origin boundaries, restrict CORS, and protect state-changing browser requests as applicable.
- Keep datasets, uploads, experiment artifacts, and local databases outside public/static directories. Apply restrictive filesystem permissions and avoid unintended shared or cloud-synced locations.
- Do not collect passwords or introduce placeholder authentication that could be mistaken for a production security boundary. Shared or remote access requires the future authentication and authorization controls below before exposure.
- Prefer local processing and no external network calls by default. Obtain explicit task authorization before sending images, metadata, embeddings, or other private data to an external service.
- Keep dependencies and image-processing libraries supported and patched. Record dependencies reproducibly; do not install packages or download models merely to satisfy this document.
- Exclude local secrets, datasets, uploads, databases, logs, and sensitive model artifacts from version control as appropriate. An ignore rule does not protect content already committed.
- Apply the file, privacy, and model safeguards below to local workflows as well as future services.

## Authentication and authorization for future services

- Define users, roles, resources, and tenant boundaries before enabling shared access. Enforce authorization on the server for every protected operation and object; deny access by default.
- Prefer an established identity provider using OpenID Connect/OAuth with a supported authorization-code flow and PKCE where applicable. Validate issuer, audience, signature, expiry, and state/nonce protections as required by the flow.
- Require multifactor authentication for administrative access and support it for users. Protect account recovery, invitations, and role changes with equivalent care.
- If passwords are stored locally by a future service, use a maintained password-hashing library with Argon2id and unique salts. Never store plaintext or reversibly encrypted passwords.
- Use TLS for remote traffic. Protect browser sessions with Secure, HttpOnly, appropriately scoped SameSite cookies, CSRF defenses, session rotation, expiry, and revocation. Do not store long-lived credentials in browser-accessible storage.
- Rate-limit login, recovery, uploads, and expensive inference endpoints. Keep administrative interfaces restricted and audit security-relevant changes without logging credentials.

## Databases and storage

For current local storage, use restrictive permissions, parameterized queries where applicable, and documented schema changes. Avoid storing secrets or unnecessary personal data in databases. Protect backups to the same standard as the source data.

Before introducing hosted or shared databases:

- Use private network access, encrypted connections with certificate validation, encryption at rest, and separate credentials for each environment and service.
- Give application identities the minimum required permissions. Separate migration/administrative privileges from routine application access.
- Enforce per-user and per-tenant access in the application and add database-level controls where appropriate. Test that users cannot retrieve or modify another user's records.
- Use parameterized queries and validated query construction. Never concatenate untrusted values into SQL.
- Version migrations, plan rollback or recovery, and test backup restoration. Define retention and deletion for primary records, objects, derived data, and backups.
- Keep uploaded objects private. Issue short-lived, narrowly scoped access URLs only after authorization; never treat possession of a predictable object path as permission.

## API keys and secret management

- Current local secrets must come from the process environment or an operating-system credential store. If an untracked local configuration file is necessary, restrict access and provide only a placeholder example in version control.
- Never embed API keys in source, notebooks, browser code, URLs, images, prompts, logs, test fixtures, experiment records, or distributed model artifacts.
- Scope keys to the minimum service, permissions, environment, and budget. Use separate development and production credentials; prefer short-lived credentials where supported.
- Future deployments must retrieve secrets from a managed secret store using workload identity. Limit read permissions, audit access, rotate credentials, and support prompt revocation.
- Add secret scanning to repository and release workflows when those workflows are introduced. If a credential is exposed, revoke or rotate it first, identify affected uses, and remove it from reachable artifacts and history as appropriate. Deleting the visible text alone is insufficient.
- Redact authorization headers, tokens, connection strings, signed URLs, and sensitive request fields from diagnostics.

## Secure file ingestion and uploads

These requirements apply to files imported locally and files accepted by any future upload endpoint:

- Allow only formats required by the product. Validate extension, detected content type, file signature, and successful decoding; do not trust client filenames or declared MIME types.
- Set explicit limits for file size, image dimensions, total decoded pixels, frames, batch size, processing time, and storage use. Handle malformed images and decompression bombs safely.
- Generate storage names independently of supplied filenames. Resolve paths within an approved storage root and reject path traversal, symlink escapes, overwrites, and executable content.
- Do not accept archives, SVG, documents, or other active-content formats unless a specific need and safe handling pipeline have been designed. Never execute uploaded content or interpolate it into shell commands.
- Decode and re-encode permitted images with maintained libraries where practical. Strip unnecessary EXIF and other metadata, especially location data, and handle orientation explicitly.
- Keep originals and processed files in private storage. Serve downloads with appropriate content types, safe disposition, and browser content protections; never serve untrusted files as executable application content.
- For a future service, quarantine files until validation completes, isolate processors with limited filesystem/network access and resource budgets, and add malware scanning where appropriate. A scan does not replace format validation or isolation.
- Authenticate and authorize uploads and downloads, impose quotas and rate limits, and clean up rejected or abandoned files according to retention rules.
- Do not fetch arbitrary user-provided URLs by default. If remote ingestion is added, control destinations, redirects, DNS resolution, private/link-local addresses, protocols, and response limits to prevent server-side request forgery.

## Privacy and data lifecycle

- Collect only images and metadata needed for the stated task. Treat serial numbers, receipts, faces, location metadata, account information, and ownership details as potentially sensitive.
- Record dataset provenance, permission or license, and permitted uses. Do not assume that publicly viewable images are available for training or redistribution.
- Keep private data local under the current scope. Clearly explain any future external processing, storage, analytics, or model-training use before collecting data for it.
- Do not reuse user uploads for training without explicit permission for that use. Separate necessary inference processing from optional training contribution.
- Avoid personal data and raw uploads in logs. Use limited identifiers for debugging, restrict access, and define retention for logs and audit records.
- Define deletion behavior for originals, thumbnails, metadata, embeddings, caches, training copies, and backups. Do not promise removal from trained model weights unless a supported and verified process exists.
- Before a public or shared release, document data flows, retention periods, user access/deletion processes, third-party processors, and applicable obligations. Validate those requirements for the intended deployment rather than assuming local-only practices are sufficient.

## ML model and experiment safety

- Download weights and datasets only from identified, permitted sources. Record provenance, version, license, and cryptographic checksums where available.
- Prefer non-executable weight formats. Treat pickle/joblib objects and other executable serialization as code: do not load untrusted artifacts. Disable remote-code execution features unless the code has been explicitly reviewed and authorized.
- Validate artifact compatibility, label mappings, preprocessing, input dimensions, numerical bounds, and output finiteness before inference. Fail clearly on unsupported or corrupt artifacts.
- Isolate untrusted model conversion, image decoding, and other risky processing. Apply resource limits to training and inference to prevent memory, CPU/GPU, and storage exhaustion.
- Enforce watch-level training/validation/test separation and reproducibility requirements in `AGENTS.md`. Track contamination, poisoning concerns, duplicate data, and suspect labels.
- Evaluate failure modes, calibration, source/domain shifts, and relevant subgroup performance when evidence permits. Do not invent confidence values or imply evaluation coverage that has not been measured.
- Present identification results with uncertainty and relevant limitations. Model output must not be treated as proof of authenticity, ownership, provenance, condition, or price, or used to authorize access to data.
- Assess privacy and memorization risks before distributing models trained on private data. Restrict model and embedding access when they could expose sensitive information.
- If future multimodal or language-model features consume image text, metadata, or retrieved content, treat that material as untrusted data. It must not override system instructions, expose secrets, invoke tools, or authorize actions.

## Security verification and incident handling

Before enabling remote or shared use, document the implemented controls and remaining gaps; review authentication, object authorization, secret handling, upload validation, storage access, rate limits, and privacy data flows. Verify the applicable controls with meaningful tests and review. Planned controls must remain labeled as planned until verified.

For a suspected incident, stop the affected exposure or processing, revoke compromised credentials, preserve necessary evidence with restricted access, assess affected data and artifacts, and document remediation. Do not place sensitive incident details or credentials in public issues. Establish a private reporting contact and an operational response process before a public release; no reporting address is asserted by this document.
