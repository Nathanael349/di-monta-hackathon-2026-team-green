# Contributing

## Branches

- `main` is what runs on the robot. It must always pass `make check`. No direct pushes:
  only merge requests.
- Work on short branches off `main`: `feat/<what>`, `fix/<what>`, `exp/<what>` for
  experiments that may be thrown away. Merge within hours, not days.

```bash
git switch main && git pull
git switch -c feat/lid-detection
# ... work, commit ...
make check
git push -u origin feat/lid-detection      # then open a merge request
```

## Before every push

```bash
make check     # ruff lint + format check + pytest
make format    # fixes formatting and import order
make hooks     # once per clone: lint runs before every commit
```

**Nothing checks your code automatically**, because there is no GitLab runner. So run `make check`
yourself before every push, and tick it in the merge request. Don't merge if it fails. After
merging, and before your slot, run it again on the up-to-date `main`: two changes that pass on
their own can fail together.

`.gitlab-ci.yml` has the same checks, but runs only when started by hand and needs a runner.
**Never set up a runner on a computer that can reach the robot** (e.g. the hardware PC): its jobs
could send commands to the robot without the server's checks.

## Commits

One logical change per commit. Subject in the imperative, ≤ 72 characters, with a type:

```text
feat: detect the lid handle in the colour image
fix: ignore zero depth when locating detections
test: fake frame with two objects
docs: how to run the dry run on the hardware PC
```

## Merge requests

Fill in the template. Above all, say **how it was tested**: unit tests, on recordings, or
on the robot (at which speed, who was at the pendant). One teammate reviews before merging.

## Tests

- Everything that does not need the robot gets a test, with `SimHardware` as the robot.
- Recorded frames go in `data/` (not committed). Tests that need them should
  `pytest.skip` when the files are missing, so `make check` passes without them.

## Dependencies

Add them to `pyproject.toml` with a lower bound (`"opencv-python-headless>=4.9"`), then
`make install`. Check they install on the hardware PC (Linux, x86_64, Python 3.10+)
before the day you need them.

## Never commit

Recordings, model weights, `.venv/`, passwords or tokens.
