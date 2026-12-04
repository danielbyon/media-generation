# Run the protected local web app

The web app provides a browser interface for Projects and reference images. It
uses the existing Python services and `SQLiteStore`. FastAPI serves the API and
compiled React assets from one origin. Node.js is needed to build and test the
frontend; it is not a production server.

## 1. Use a new application database

Choose three owner-only paths that do not overlap: one for the application
database, one for published media, and one for upload staging. Use a fresh
schema-13 application database. Also identify the existing qualification
database, media directory, and evidence directory. Supply all three protected
paths to both web commands below. Each protected path must be absolute and
already exist. The application resolves aliases and rejects path overlap or
an existing-file identity collision before opening or creating app storage.
Do not point the web app at the schema-12 qualification database or its media
and evidence paths. The web app does not migrate or rewrite those files. The
previously qualified inference candidate remains the selected candidate.

Build the frontend before starting the app from a source checkout:

```sh
cd frontend
npm ci
npm run build
```

The build writes static files into the Python package. A wheel built from the
repository includes those files. The server exits at startup if the compiled
frontend is missing.

Install the Python package in the environment that will run the CLI:

```sh
python3 -m pip install .
```

Set the owner password in a terminal. The command prompts twice and does not
accept a password argument:

```sh
media-generation web-password \
  --db /var/lib/media-generation/studio/application.sqlite3 \
  --protected-qualification-db /absolute/path/to/qualified.sqlite3 \
  --protected-qualification-media-dir /absolute/path/to/qualified/media \
  --protected-qualification-evidence-dir /absolute/path/to/qualification/evidence
```

Replace each protected-path example with the corresponding existing path from
the approved qualification records. Use 14 to 1,024 characters and do not
include a NUL character. The app stores an Argon2id password hash. Running the
command again changes the password and revokes existing browser sessions.

Start the app on loopback:

```sh
media-generation web \
  --db /var/lib/media-generation/studio/application.sqlite3 \
  --media-dir /var/lib/media-generation/studio/media \
  --staging-dir /var/lib/media-generation/studio/staging \
  --protected-qualification-db /absolute/path/to/qualified.sqlite3 \
  --protected-qualification-media-dir /absolute/path/to/qualified/media \
  --protected-qualification-evidence-dir /absolute/path/to/qualification/evidence \
  --host 127.0.0.1 \
  --port 8000
```

The app checks that all three paths are separate and private. At startup it
reconciles pending publications before accepting requests. If an import becomes
unresolved while the server is running, its operation status reports
`unresolved`, the request returns a retryable error, and new reference imports
pause. Project and media reads and operation-status lookups remain available.
Restart the same app with the same paths to run existing publication
reconciliation, then check `/api/status` and the operation-status endpoint.

## 2. Put an HTTPS proxy in front for LAN access

The app listens on loopback. Run the owner-managed reverse proxy on the same
host so it can terminate HTTPS and forward requests to the app. Configure the
proxy to preserve the public `Host` header and send `X-Forwarded-Proto: https`
and `X-Forwarded-For`. Give the app the exact public origin and the IP address
or restricted CIDR from which the proxy connects:

```sh
media-generation web \
  --db /var/lib/media-generation/studio/application.sqlite3 \
  --media-dir /var/lib/media-generation/studio/media \
  --staging-dir /var/lib/media-generation/studio/staging \
  --protected-qualification-db /absolute/path/to/qualified.sqlite3 \
  --protected-qualification-media-dir /absolute/path/to/qualified/media \
  --protected-qualification-evidence-dir /absolute/path/to/qualification/evidence \
  --host 127.0.0.1 \
  --port 8000 \
  --public-origin https://studio.example.net \
  --trusted-proxy-ip 127.0.0.1
```

Replace the example origin and proxy address with the values for the owner’s
proxy. Repeat `--trusted-proxy-ip` for additional proxy addresses. The app
rejects wildcard binds, wildcard proxy trust, untrusted forwarded headers,
unexpected hosts, and requests whose scheme does not match the configured
origin. Forwarded headers from other addresses are not trusted. The proxy must
be the only LAN path to the loopback app.

Local HTTP mode is limited to a loopback origin for use on the same machine. A
VPN can add network protection, but it does not provide HTTPS. Do not expose the
HTTP listener to a LAN client. For LAN use, configure and verify HTTPS at the
owner-managed proxy.

## 3. Browser security and API behavior

The browser login uses a revocable 12-hour session cookie. The cookie is
HttpOnly, SameSite Strict, and marked Secure when the external origin uses
HTTPS. SQLite stores a digest of the session token. Mutating requests require a
session-bound CSRF token and the exact configured origin. The app also checks
the `Host` header on every request. Forwarded headers are trusted only from the
configured proxy addresses.

The API is under `/api`. The authenticated OpenAPI document is available at
`/api/openapi.json`; the app does not serve an external documentation UI. Media
responses contain bytes read and verified from one pinned file descriptor.
Project references do not expose filesystem paths. Unknown API and media paths
return errors instead of the frontend page.

Reference images are limited to 32 MiB. The browser rejects larger files before
calculating their upload digest, and the server enforces the same byte limit.
The server returns a retryable overload response when both transfer slots are
occupied. It relies on Starlette's multipart parser to close temporary files
after rejected or interrupted uploads.

## 4. Build and run browser checks

Use Node 26 and a Python environment with the project dependencies installed.
From the repository root, install the Python package and its test dependencies,
then install the frontend dependencies and Playwright browser:

```sh
make install PYTHON=/absolute/path/to/python
cd frontend
npm ci
npx playwright install chromium
npm run typecheck
npm run build
PYTHON=/absolute/path/to/python npm run test:e2e
```

The browser runner builds and installs a wheel in a temporary target, then
starts the app with isolated Python. It fails if the application package or
compiled assets resolve outside that installed target. Playwright signs in,
creates a Project, checks that an oversized image is rejected before an import
request is sent, then uploads a small image and checks its verified preview.
Its retained network record contains normalized origins, methods, resource
types, statuses, and external attempts without request paths, queries, or
Project content. The runner removes its temporary data after the run. This
check does not establish that a real reverse proxy, certificate, or second LAN
device is configured correctly.
