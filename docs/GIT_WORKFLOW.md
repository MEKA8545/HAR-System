# Git workflow
Each member works on the feature branch listed in README. Do not push directly to main. Pull latest main into your branch before work and before PR; coordinate shared config changes with the lead.

```bash
git clone https://github.com/MEKA8545/HAR-System.git
cd HAR-System
git fetch origin
git switch feature/cnn  # replace with your branch
git pull --ff-only origin feature/cnn
git merge origin/main
# edit your assigned files
git status
git add models/cnn results/cnn
git commit -m "Implement CNN baseline"
git push origin feature/cnn
```
Open a pull request to main, reference your issue with Closes #<number> only when the entire task is complete (preprocessing may use an early PR with Refs instead). Lead reviews/merges. For data handoff, merge preprocessing code early; communicate split metadata and private artifact location. Never force-push shared branches, commit datasets, weights, virtual environments, credentials, or private links. If conflicts occur, resolve with the lead. GitHub permissions/branch protection are not enforced by this document.
