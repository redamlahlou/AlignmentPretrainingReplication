# INFRA.md: cloud resources for this project

Single source of truth for what exists, what bills, and how to resume. Update it whenever a
resource is created, stopped or deleted. Secrets are never written here (keys referenced by path).

## Snapshot: 2026-11-14 (live reads via the Runpod MCP tools)

| Provider | Resource | Name / ID | Size | Zone | Status |
|---|---|---|---|---|---|
| Runpod | Pod | `alignment-pretraining-gpu` / `i52wlg8hrfexqz` (created 2026-11-22 19:52 UTC, followup4: human-persona batching check; `ttipjza1w6crls` in US-MD-1 deleted after 1 min: host crashlooped on "layer does not exist") | A100 SXM 80GB, 250 GB /workspace, $2.19/h | US-WA-1 | DELETED 2026-11-22 ~20:25 UTC after a verified fetch |
| Runpod | Pod | `alignment-pretraining-gpu` / `4cg8t0wajn3auy` (created 2026-11-22 17:03 UTC, followup3: margin check + Align E2E rerun) | A100 SXM 80GB, 250 GB /workspace, $2.19/h | US-MD-1 | DELETED 2026-11-22 18:50 UTC after a verified fetch |
| Runpod | Pod | `alignment-pretraining-gpu` / `72zojwwf73ohn9` (created 2026-11-21 16:10 UTC, items 3-5 / followup2) | A100 SXM 80GB, 250 GB /workspace | US-WA-1 | DELETED 2026-11-22 (results committed 4760944) |
| Runpod | Network volumes | none | | | `list-network-volumes` -> [] (EU-SE-1 volume deleted 2026-11-13) |
| Runpod | Global volumes | none | | | `list-global-volumes` -> [] |
| Runpod | SSH key | `mac` (ED25519, SHA256:/PAjei8JtintF6W/A5BYQZISE/JNAg9C36u+dAFUlDM) = `~/.ssh/id_ed25519.pub` | | account | registered |
| Runpod | API key for self-stop | Reda's key; Runpod secret `rp_stop_key` injected as RP_STOP_KEY (fallback: `/workspace/.rp_key`, placed by Reda; never printed) | | | only on pods; none exist |
| Scaleway | (none billing) | Reda checked the console 2026-11-14: nothing billing | | | not used (replaced by Runpod) |
| Lambda | (none) | payment declined 2026-11-13 | | | not used |

Billing: nothing running (list-pods empty, 2026-11-22 18:50 UTC; followup3 cost $3.75). Past pods (all terminated): `v39d7z85xfwrv8` (lost its GPU while
stopped), `ejh0yplaw3jfjj` "alignment-pretraining-gpu-2" (US-KS-2, v0 runs, deleted after results
were copied), `p5nsmt8tqspl37` (US-KS-2, Phase 4 base matrix, deleted 2026-11-18 after results were committed), `9lc5d42nrrt6xh` (US-MD-1, E2E fp32-head sensitivity, deleted 2026-11-18 after results were committed), `2synsq2r5u2d9l` (US-KS-2, Phase 5, deleted 2026-11-18 after results were committed), `isiy2nlnvan87s` (US-WA-1, control C, deleted 2026-11-18 after results were committed), `m8wvh849s8mupv` (Q1/Q2 failed launch, deleted 2026-11-19), `4ceytfe7lgee6b` (US-MD-1, Q1+Q2, deleted 2026-11-19 after results were committed), `72zojwwf73ohn9` (US-WA-1, items 3-5, stopped by a billing stop 21 Nov, restarted to fetch, deleted 2026-11-22 after results were committed).

## Standard GPU pod (what to re-create)

Runpod `create-pod`, Secure cloud, ~$2.19/h while running:
```json
{"name": "alignment-pretraining-gpu", "image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
 "cloud": "SECURE", "gpu": {"id": "NVIDIA A100-SXM4-80GB", "count": 1, "minCudaVersion": "12.8"},
 "disk": 50, "ports": ["22/tcp"], "startSsh": true, "startJupyter": false,
 "env": {"HF_HOME": "/workspace/hf"}, "mounts": {"persistent": {"size": 250, "path": "/workspace"}}}
```
Read stock first (`list-gpu-types` with AVAILABILITY, POD). No network volume: the pod disk at
/workspace survives stop, but a stopped pod is tied to its host and can lose its GPU.
Repo: /workspace/AlignmentPretraining. Caches: HF_HOME=/workspace/hf, UV_CACHE_DIR=/workspace/.uv-cache.

## Resume commands

1. **Create the pod** (Claude, via MCP; quote the price first). Read the SSH address from
   `get-pod` (`ssh.direct`: `root@<ip> -p <port>`); it changes on every stop/start.
2. **Ship the code** (the pod has no GitHub credentials):
   ```bash
   git bundle create /tmp/repo.bundle main
   scp -P <port> /tmp/repo.bundle scripts/pod/setup.sh root@<ip>:/workspace/
   ssh -n -p <port> root@<ip> 'setsid nohup bash /workspace/setup.sh </dev/null >/workspace/setup.log 2>&1 &'
   scripts/pod/remote.sh wait root@<ip> <port> /workspace/SETUP_RC 3600   # then: cat it (0 = ok), tail setup.log
   ```
   Wait on sentinel files, never on process names: `pgrep -f x` over ssh matches its own command line.
3. **Self-stop key**: preferred (24 Nov): Reda stores his key once as the Runpod secret `rp_stop_key`
   (console > Secrets; he does this himself). Claude then creates pods with the env var
   `RP_STOP_KEY={{ RUNPOD_SECRET_rp_stop_key }}`, and `pod_job.sh` reads it, so no key is pasted per pod.
   Fallback while that secret does not exist: Reda puts the key in `/workspace/.rp_key` himself.
   `/workspace` is a MooseFS fuse mount that ignores chmod: the file stays mode 666 (checked 18 Nov).
   Accepted: the pod has a single user (root). Delete the pod, not just stop it, when done.
4. **Run a job** through the autostop wrapper (stops only after a verified fetch, 2 h fallback):
   ```bash
   scripts/pod/remote.sh launch root@<ip> <port> scripts/pod/jobs/<job>.sh   # prints LAUNCHED, returns in ~5 s
   scripts/pod/remote.sh wait   root@<ip> <port> /workspace/JOB_DONE         # then fetch (step 5)
   ```
   Launching by hand: stdin must be `</dev/null` and the job needs `setsid`, or ssh hangs until the job ends.
   A new host needs the batched + repeat hard checks first (`python -m src.hard_checks --check batched|repeat`).
5. **Fetch results** (copies, checks sha256, then releases the stop):
   ```bash
   scripts/pod/fetch_results.sh root@<ip> <port>
   ```
   Exit 0 = verified, job succeeded. Exit 4 = verified and released, but the job FAILED: its
   resumable part files are in `results/pod_parts/` (git-ignored) and still on the pod volume.
   Exit 1/2 = nothing released. After the stop, check that `/workspace/STOP_FAILED` does not exist
   (or that the console shows the pod stopped): the self-stop retries 6 times, then gives up loudly.
6. **Clean up**: delete the pod once results are on the Mac and committed; update this file.

## Open infra items
- Extension 2 needs multi-GPU (~124 GB optimizer state before activations); shape not chosen yet.
