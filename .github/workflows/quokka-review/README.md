# quokka-review runner

`/quokka-review [instructions]`, as the start of a pull request comment, starts [`quokka-review.yml`](../quokka-review.yml). Claude builds and runs the pull request in a container on a self-hosted machine, following the [quokka-review skill](../../../.agents/skills/quokka-review/SKILL.md), and the verdict comes back as a comment. The commenter needs write access, and the pull request must come from a branch of this repository.

| File | Runs | Does |
|---|---|---|
| `run_review.sh` | on the host | starts the container, copies the results out |
| `in_container.sh` | in the container | clones the pull request, runs Claude |
| `job_started_hook.sh` | on the host, before each job | refuses every other workflow |

## Setting up the runner

You need a Linux machine with Singularity, an image holding Claude Code and the CUDA toolchain, and about 20 GB free on a local disk.

1. **Create a Claude token.** Run `claude setup-token` and save what it prints. Reviews count against that account's limits.

   ```bash
   mkdir -p ~/.config/quokka-review
   (umask 077; cat > ~/.config/quokka-review/claude-token)   # paste, Enter, Ctrl-D
   ```

2. **Register the runner.** A repository admin opens *Settings → Actions → Runners → New self-hosted runner* and gives you the registration token, which lasts an hour. Unpack the runner as that page shows, then:

   ```bash
   ./config.sh --url https://github.com/quokka-astro/quokka --token <token> --labels quokka-review --name <host>-review
   ```

3. **Install the hook** outside the runner's work directory, before starting the runner:

   ```bash
   install -m755 .github/workflows/quokka-review/job_started_hook.sh ~/.config/quokka-review/
   ```

4. **Write `.env`** in the runner's directory, with absolute paths. `run_review.sh` lists the optional settings.

   ```
   ACTIONS_RUNNER_HOOK_JOB_STARTED=/home/<you>/.config/quokka-review/job_started_hook.sh
   QUOKKA_REVIEW_IMAGE=/local/disk/quokka-linux-amd64-cuda-claude-codex.sif
   QUOKKA_REVIEW_TOKEN_FILE=/home/<you>/.config/quokka-review/claude-token
   ```

   Keep the image on a local disk: from NFS, the first use of each compiler takes about 40 s.

5. **Keep it running** with cron, which needs no root:

   ```
   */5 * * * * cd /path/to/actions-runner && flock -n .lock ./run.sh >> runner.log 2>&1
   ```

## What is and isn't protected

- **The host:** the pull request's code runs only in the container, which sees none of the host's files except a read-only checkout of the default branch. The hook stops other workflows, including edited copies of this one on a branch, from using the runner. Don't run it without the hook.
- **The repository:** the container's GitHub token is read-only. A separate job on a GitHub-hosted runner posts the comment.
- **The Claude token is exposed to the pull request's code**, because Claude and the code it runs share the container. Results that contain the token are dropped, but code written to steal it could send it elsewhere. This is why forks are refused: everyone who can push a branch is trusted with it. If in doubt, revoke the token and create a new one.
- **The network is open**, including the host's local network.
