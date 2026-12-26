# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `mhr-mocap` (for example in the FastAPI job server, artifact streaming, webhook delivery, or media ingestion), please report it privately via GitHub Security Advisories rather than opening a public issue.

Please include:
- A description of the vulnerability and affected component/version
- Steps to reproduce or a minimal proof of concept
- Any suggested mitigation

## Deployment Security Checklist (`mhr-mocap serve`)

When exposing the FastAPI job server beyond localhost:

1. **Always set `MHR_MOCAP_API_KEY`** and place the server behind TLS (HTTPS reverse proxy such as Nginx, Caddy, or Envoy). Without `MHR_MOCAP_API_KEY`, endpoints accept unauthenticated requests.
2. **Keep `--allow-local-paths` disabled** (default) unless the server is strictly isolated on a trusted single-tenant host. Enabling it permits callers to reference server-local file paths.
3. **Keep `--allow-private-urls` disabled** (default). By default, `video_url` downloads and `webhook_url` callbacks resolve DNS and reject loopback, private RFC 1918/4193, link-local (including cloud metadata `169.254.169.254`), multicast, and reserved IP addresses, including across HTTP redirects. Only pass `--allow-private-urls` when webhooks or video sources intentionally live on a trusted internal network.
4. **Verify webhook signatures** on your receiver using constant-time HMAC-SHA256 comparison against the `X-MHR-Mocap-Signature: sha256=<hex>` header and raw HTTP body.
5. **Run as a non-root user** (the included `Dockerfile` runs as UID `1000` user `mocap`) and enforce upload/disk quotas on `--work-dir`.
6. **Review third-party model licenses** in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before commercial or public-facing deployment.
