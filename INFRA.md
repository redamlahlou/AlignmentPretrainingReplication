# INFRA.md: cloud resources for this project

Single source of truth for what exists, what bills, and how to resume. Update it whenever a
resource is created, stopped or deleted. Secrets are never written here (keys referenced by path).

## Snapshot: 2026-11-14 (live reads via the Runpod MCP tools)

| Provider | Resource | Name / ID | Size | Zone | Status |
|---|---|---|---|---|---|
| Runpod | Pods | none | | | `list-pods` -> [] |
| Runpod | Network volumes | none | | | `list-network-volumes` -> [] (EU-SE-1 volume deleted 2026-11-13) |
| Runpod | Global volumes | none | | | `list-global-volumes` -> [] |
| Runpod | SSH key | `mac` (ED25519, SHA256:/PAjei8JtintF6W/A5BYQZISE/JNAg9C36u+dAFUlDM) = `~/.ssh/id_ed25519.pub` | | account | registered |
| Runpod | API key for self-stop | Reda's key; copied to `/workspace/.rp_key` on each new pod (never printed) | | | only on pods; none exist |
| Scaleway | (none billing) | Reda checked the console 2026-11-14: nothing billing | | | not used (replaced by Runpod) |
| Lambda | (none) | payment declined 2026-11-13 | | | not used |

Nothing on Runpod or Scaleway is billing. Past pods (all terminated): `v39d7z85xfwrv8` (lost its GPU while
stopped), `ejh0yplaw3jfjj` "alignment-pretraining-gpu-2" (US-KS-2, v0 runs, deleted after results
were copied).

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
   ssh -p <port> root@<ip> 'bash /workspace/setup.sh'
   ```
3. **Self-stop key**: Reda puts his Runpod API key in `/workspace/.rp_key` (he does this himself).
4. **Run a job** through the autostop wrapper (stops only after a verified fetch, 2 h fallback):
   ```bash
   ssh -p <port> root@<ip> 'cd /workspace/AlignmentPretraining && nohup scripts/pod/pod_job.sh /workspace/<job>.sh >/dev/null 2>&1 &'
   ```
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
