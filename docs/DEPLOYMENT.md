# Deployment and operations

## Boundary

`docker compose up --build` starts the app with the research model off, a loopback-bound web proxy and a private API. With the model off, the browser checks photos itself and uploads nothing, so the web files alone are a complete app on any static host. With the model on, the API receives dermatoscope photos only (`POST /api/v1/photo`). Symptom answers and journals stay in the browser. Public diagnosis is outside the supported release scope. The application needs no external credentials. The API does not read `.env`.

## Ingress

Use a trusted TLS ingress. Preserve body/time/rate limits and same-origin routing. Restrict API access to the proxy; never forward arbitrary client headers as trusted identity. Default API rate limiting is process-local and conservative (all proxy traffic shares its bucket). Nginx limits by its socket peer; behind another proxy, real-IP trust must be configured only for known ingress addresses. Multi-instance deployments need a shared rate-limit store or upstream enforcement. Limits are abuse controls, not authentication.

Pages and API responses use no-store, so personal results are never cached. Files under `/assets/` have a content hash in their name and are cached for a year. Security headers include CSP, no framing, no MIME sniffing, and no referrers. The only inline-style allowance is for React style properties; no inline scripts are permitted. Fonts ship locally. No telemetry by default. Preserve these controls when adding CDN or ingress layers. Resolve maintained base-image tags to tested digests in the release process; the local baseline tracks patched Python, Node and stable nginx images.

## Research model

The API image already has ONNX Runtime and needs no TensorFlow. To turn the model on, put `dermoscopy.onnx` and `dermoscopy.json` in `models/` and start with `ENABLE_MODEL=true docker compose up --build --wait`. Set `REQUIRE_MODEL=true` as well if the service should report itself as not ready without it. Load only files you made or trust. The weights inherit the noncommercial licence of their training data. Read the [model card](MODEL_CARD.md) first.

## Uploads and compute

The proxy caps requests at 11 MB; the app caps images at 10 MB and 20 MP. Multipart overhead is bounded by the ingress. Direct ASGI exposure without an ingress is unsupported. Application concurrency is bounded; model execution is serialized to protect shared native runtime state. A request timeout cannot kill a hung native inference thread: configure process/container watchdogs and resource limits. 

Temporary upload spooling uses the container's bounded tmpfs; no persistent disk volume for images. Disable request-body capture, tracing of request payloads and proxy body buffering. Do not enable infrastructure request recording on these endpoints. Raw photos, metadata and model scores should not appear in analytics/logs. Encryption at rest, retention and user access design are required before adding server-side health records.

## Health

- `/health`: process alive and whether a model is loaded.
- `/ready`: ready to serve with the model off; `REQUIRE_MODEL=true` makes missing model a 503.
- `/api/v1/model`: whether the model is on and which kind of photo it knows. The browser asks this before it offers an upload.

Monitor latency, status-code counts, resource exhaustion and model availability without retaining personal payloads. Alert on readiness failures and error-rate increases. Review dependencies regularly; Python runtime pins and `web/package-lock.json` make current direct versions reproducible. Lock transitive Python dependencies with platform-specific hashes for a release image, produce an SBOM, and scan built images before promotion.

## Backup and rollback

No server records to back up. Journal is browser-local and users export their own copies; deleting browser data removes persisted notes. Back up trusted model artifacts outside Git with hash/version metadata. Roll back application image and artifact set together. The model can be turned off without losing any other function.

## Still required before public medical launch

Clinical validation and clinician content review, threat model and penetration review, jurisdiction-specific medical/privacy assessment, restore/load/soak tests, incident/on-call process, accessibility review with real assistive technology, representative device testing, and monitored infrastructure. Software test success is not clinical approval.
