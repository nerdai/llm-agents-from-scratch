---
name: version-bump
description: Bump the package version (major, minor, or patch), then sync CITATION.cff (version + date-released), src/_version.py, and CHANGELOG.md. Use when asked to cut a release or bump the version.
---

# Version Bump

Bump the package version and keep all version references in sync.

## Arguments

The user must specify the bump type: `major`, `minor`, or `patch`.

If no bump type is given, ask the user before proceeding.

## Steps

### 0. Create a new branch

Create and switch to a new branch named `version-bump-<new_version>` (determine the new version by inspecting the current version first, then applying the bump type):

```bash
git checkout -b version-bump-<new_version>
```

### 1. Bump the package version

Run `uv version --bump <bump_type>` where `<bump_type>` is `major`, `minor`, or `patch`.

```bash
uv version --bump <bump_type>
```

Capture the new version from the output (e.g. `0.0.15`). Strip the leading `v` if present.

### 2. Update `CITATION.cff`

In `CITATION.cff`, replace the `version:` line with the new version, and replace the `date-released:` line with today's date in `YYYY-MM-DD` format:

```yaml
version: "<new_version>"
date-released: "<today_date>"
```

### 3. Update `src/llm_agents_from_scratch/_version.py`

Replace the `VERSION` value with the new version string:

```python
VERSION = "<new_version>"
```

### 4. Update `CHANGELOG.md`

The changelog follows [Keep a Changelog](https://keepachangelog.com/) format.

- Find the `## Unreleased` heading near the top of the file.
- Replace it with `## [<new_version>] - <today_date>` where `<today_date>` is today's date in `YYYY-MM-DD` format.
- Insert a new `## Unreleased` section immediately above the versioned heading, with an empty `### Added` subsection:

```markdown
## Unreleased

### Added

## [<new_version>] - <today_date>
```

### 5. Relock the apps that depend on the library by path

`extra/a2a-from-scratch-hailstone` and
`extra/a2a-from-scratch-hailstone-streaming` depend on the library by path
(`../..`), so their lockfiles record its version and extras. Left stale, every
`uv run` in those folders rewrites the lockfile. Relock both with the latest
`uv`, since an older local `uv` downgrades the lockfile format:

```bash
(cd extra/a2a-from-scratch-hailstone && uvx uv@latest lock)
(cd extra/a2a-from-scratch-hailstone-streaming && uvx uv@latest lock)
```

### 6. Verify changed files

Run `git diff --name-only` and confirm that only the following files are modified:

- `CHANGELOG.md`
- `CITATION.cff`
- `pyproject.toml`
- `src/llm_agents_from_scratch/_version.py`
- `uv.lock`
- `extra/a2a-from-scratch-hailstone/uv.lock`
- `extra/a2a-from-scratch-hailstone-streaming/uv.lock`

If any other files are modified, stop and report them to the user before proceeding.

### 7. Commit

Stage the seven files above and commit:

```bash
git add CHANGELOG.md CITATION.cff pyproject.toml src/llm_agents_from_scratch/_version.py uv.lock
git add extra/a2a-from-scratch-hailstone/uv.lock extra/a2a-from-scratch-hailstone-streaming/uv.lock
git commit -m "v<new_version>"
```

### 8. Open a pull request

Push the branch and open a PR:

```bash
git push -u origin version-bump-<new_version>
gh pr create --title "version: bump version to v<new_version>" --body ""
```

### 9. Confirm

Print a summary of all changes made:
- New version
- Files updated: `pyproject.toml`, `CITATION.cff`, `src/llm_agents_from_scratch/_version.py`, `CHANGELOG.md`, the root `uv.lock` and the two `extra/` lockfiles
- Branch created and PR URL
