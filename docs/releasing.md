# Releasing memserv-mcp

Releases are built and uploaded by GitHub Actions. Publishing uses PyPI
trusted publishing (OIDC), so no API token is stored in the repository.

## One-time PyPI setup

1. In GitHub, create an environment named `pypi`
   (Settings → Environments → New environment). No secrets are required.
2. On PyPI, open **Publishing** and add a **pending trusted publisher**:
   - PyPI project name: `memserv-mcp`
   - Owner: your GitHub user or organization
   - Repository: this repository
   - Workflow name: `release.yml`
   - Environment: `pypi`
3. The first release claims the pending publisher; later releases reuse it.

If you cannot use trusted publishing, add a `PYPI_API_TOKEN` secret and pass
`password: ${{ secrets.PYPI_API_TOKEN }}` to the publish step instead. Do not
configure both.

## Release checklist

1. Finish the workorders/backlog items for the release.
2. Bump the version in **both** places:
   - `pyproject.toml` → `[project].version`
   - `src/memserv/__init__.py` → `__version__`
3. Move `CHANGELOG.md` entries under the new version heading.
4. Run the local gate:

   ```bash
   .venv/bin/python -m pytest -q
   .venv/bin/ruff check src tests
   rm -rf dist && .venv/bin/python -m build
   ```

5. Commit, then tag and publish a GitHub Release:

   ```bash
   git tag -a v0.1.0 -m "memserv 0.1.0"
   git push origin v0.1.0
   gh release create v0.1.0 --title "memserv 0.1.0" --notes-from-tag
   ```

   A published release triggers `.github/workflows/release.yml`.

## What the workflows do

`ci.yml` runs on every push and pull request:

- `test`: Python 3.11–3.14 matrix, lint, full suite.
- `offline`: installs only the base package plus pytest and asserts the base
  path imports no optional dependency (`tests/test_offline_imports.py`).
- `build`: builds sdist + wheel, smoke-tests the wheel, uploads `dist/`.

`release.yml` runs when a release is published:

1. `verify` checks out the release tag, runs lint and the full suite, asserts
   the tag, `pyproject.toml`, and `memserv.__version__` all agree, builds both
   artifacts, and smoke-tests the wheel.
2. `publish` downloads `dist/` and uploads to PyPI with trusted publishing.

The publish job only runs if `verify` passes, so a red suite or a mismatched
tag cannot reach PyPI. Marking a GitHub release as a prerelease skips the
publish job while still running the verification.
