# Guarded Qwen4-35B-A3B on PolyStrata (8 GB GPU)

A complete, measured recipe for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) locally on a laptop with an 8 GB GPU, at 262k context, with [PolyStrata](https://github.com/simplexai-labs/PolyStrata) as the engine, plus **verbatim-guard**: a small response-side proxy that repairs the model's date-path flattening defect in tool-call arguments before they reach your tools.

Everything here was tuned and measured on real agent traffic, not synthetic benchmarks. Nothing leaves your machine.

## What you get

On the reference hardware (see below), with the exact configuration in this guide:

| Metric | Measured |
| --- | --- |
| Context window | 262,144 tokens |
| Decode speed | 33-45 t/s at 26-34k ctx, 23-26 t/s at 46-67k, 33-40 t/s at 85-105k |
| Cold prefill | ~1,000 t/s (25.7k-token prompt in ~26 s) |
| Warm prefill (marginal, at depth) | 520-610 t/s |
| Replayed cached prefix (26k tokens) | <= 2 s |
| Expert cache hit rate | 62-81 % |
| Hard VRAM failures across sessions | 0 |

## The defect verbatim-guard fixes

Qwen4-35B-A3B has a base-model, representational defect: when asked to copy a nested date path like `mails/2026/04/08/report.md`, it frequently emits the flat ISO form `mails/2026-04-08/report.md`, even when the correct spelling is right there in the conversation, even at temperature 0, even when the prompt says "copy it exactly".

Evidence gathered while building this stack:

- Identical failure signature at 3.25, 4.5 and 8.5 bits-per-weight quantizations, so it is not a quantization artifact.
- The model's own chain-of-thought quotes the nested target as the flat form at input level: it *perceives* the path as flat. This matches the BPE date-fragment mechanism described in [arXiv 2505.16088](https://arxiv.org/abs/2505.16088), and the general finding that exact span copying is a decoding-time control problem prompts do not solve ([arXiv 2607.16072](https://arxiv.org/abs/2607.16072)).
- Reproduced on the hosted full-BF16 API by independent users: [HF discussion #166](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/166) (2/30 correct on the vendor's own hosted endpoint).

For a coding or assistant agent this is worse than a typo: the flat path does not exist, so every read fails with ENOENT, the error echo re-enters the conversation as "evidence", the agent retries the same wrong path, burns turns, and can end up confabulating successful tool calls. A sibling tool for the URL flavor of the same defect (dates in URLs flattened to hyphens, causing 404s) exists at [url-date-slash-restore](https://github.com/Harry-2546/url-date-slash-restore); verbatim-guard covers the case that one explicitly does not: bare file paths with no scheme or host.

verbatim-guard sits between your client and the server, watches only `tool_calls[].function.arguments` in responses, and rewrites a flattened date path back to the spelling that trusted sources in the conversation actually use. Requests are forwarded byte-identical (the server's prefix cache is never disturbed). Everything else passes through untouched. Design details below.

## Reference hardware

| Component | Reference machine |
| --- | --- |
| CPU | Intel Core Ultra 7 265H (Arrow Lake-H, 6P+8E+2LPE, AVX2, no AMX) |
| RAM | 64 GB DDR5 dual-channel |
| GPU | NVIDIA RTX PRO 1000 Blackwell, 8 GB dedicated, sm_120 |
| OS | Windows 11, NVIDIA driver with CUDA 13.x |
| Disk | NVMe SSD, ~80 GB free needed for the model files |

The recipe scales in the obvious directions: less RAM hurts (the model maps ~12 GiB and the engine pins host-memory tiers), a 12 GB+ card makes several VRAM knobs unnecessary, and pre-sm_120 cards should replace `--kv nvfp4` with `--kv q8_0` (see step 3).

## Architecture

```
client (any OpenAI-API app or agent)
   |
   | http://127.0.0.1:1235/v1
   v
verbatim-guard  (aiohttp proxy, repairs date paths in tool-call args)
   |
   | http://127.0.0.1:1234/v1
   v
PolyStrata server (strata-poly engine, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 262k ctx)
   |
   v
GGUF files: shard 1 (weights) + shard 2 (PLE n-gram table), memory-mapped
```

Two ports, one machine. The guard is the only component that transforms anything; if you delete it from the chain, the client talks to 1234 directly and gets raw (still flattened) tool args.

## Step 1 - Install PolyStrata

1. Get [PolyStrata](https://github.com/simplexai-labs/PolyStrata) v0.2.20-poly.13 or newer (verified end to end on v0.2.20-poly.15). The Windows one-click path is `START-HERE.bat`; the `qwen4-gsq` model family used here needs a recent release.
2. Let setup create its venv and download or compile the `strata-poly` engine. Both the prebuilt binary and a local compile work; the numbers in this guide are from the prebuilt poly.15 engine.
3. Do not start the server yet.

## Step 2 - Get the model files

The quant is [ISTA-DASLab's GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): a jointly-learned non-uniform quant that scores at parity with the BF16 base on the authors' benchmark suite (task average 100.2 % of base), while mapping only ~12 GiB, which is what makes a 64 GB machine with other things in RAM viable at 262k context.

Three files (sizes are exact, verify after download):

| File | Size (bytes) | Role |
| --- | --- | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | weights (shard 1) |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 | PLE n-gram table, Q8_0 (setup default) |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | PLE n-gram table, BF16 (recommended) |

Download notes:

- The `hf download` CLI fails on some Windows setups; the reliable, resumable pattern is `hf_hub_download` from any Python with `huggingface_hub` installed:

```powershell
python -c "from huggingface_hub import hf_hub_download; p = hf_hub_download(repo_id='ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', filename='Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf', local_dir=r'C:\models\gsq-staging'); print(p)"
```

  Repeat for `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` and `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`. Re-running the same command resumes; it is safe to interrupt.
- Stage all three in one folder, then point setup at it with `--gguf-dir` so nothing is re-downloaded:

```powershell
cd <PolyStrata root>
terminal\.venv\Scripts\python.exe terminal\setup.py --family qwen4-gsq --model IQ3_XXS --yes --no-start --vision no --gguf-dir "C:\models\gsq-staging"
```

**Why the BF16 table:** the authors benchmarked every published number with the BF16 table and explicitly did not benchmark the Q8_0 one; a community A/B measured the Q8_0 table at KL 0.015 vs BF16 (small, but the BF16 is the *measured* configuration and costs only disk). The table is read once per token from disk via mmap, so it costs no VRAM and no measurable speed.

**Swapping the table in:** the engine finds shard 2 *by name* next to shard 1. Setup installs the Q8_0 table under the shard-2 name. To use BF16: move (do not overwrite, and do not delete the original) the Q8_0 file aside, then move the BF16 file in under the shard-2 name:

```powershell
Move-Item "C:\models\gsq-staging\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf" "C:\models\gsq-staging\Qwen4-35B-A3B-ngram-Q8_0.gguf.keep"
Move-Item "C:\models\gsq-staging\ngram\Qwen4-35B-A3B-ngram-BF16.gguf" "C:\models\gsq-staging\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
```

Verify the shard-2 file is exactly 40,960,917,696 bytes. Caveat: setup re-verifies its pins *by name*, so any future setup or update run on this family restores the Q8_0 table; re-run the swap afterwards.

## Step 3 - Tune the run config

Setup writes a run config (e.g. `terminal\strata-qwen4-gsq-iq3_xxs.json`). Edit it to the following; this is the configuration every number in this guide was measured with.

Engine args:

```json
"args": [
  "--kv", "nvfp4",
  "--conversation-cache-mib", "auto",
  "--threads", "7",
  "--vram-pool",
  "--vram-reserve-mib", "1536",
  "--max-context", "262144"
],
"mtp": false,
"port": 1234,
"sampling": {
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 20,
  "min_p": 0.0,
  "presence_penalty": 0.0,
  "repetition_penalty": 1.0
}
```

Why each piece:

| Setting | Why |
| --- | --- |
| `--kv nvfp4` | Qwen4-35B-A3B is QAT-trained for a 4-bit (NVFP4) KV cache; this is the native format, ~5.6 KB/token, so 262k of context costs ~1.4 GB instead of 2.8+. Verified by teacher-forced agreement probes on this exact stack (98.3 % top-1 vs fp16, vs 99.1 % for q8_0, both fine). On pre-sm_120 GPUs use `--kv q8_0` instead. |
| `--conversation-cache-mib auto` | Parks idle conversations' KV rows to host memory so a new conversation can always grow. Without it, long multi-conversation sessions hard-fail with "not enough VRAM to grow the attention cache". |
| `--vram-pool` + `--vram-reserve-mib 1536` | The pool claims VRAM once at load and trades it between KV and expert cache; the reserve is the margin *outside* the pool that must absorb the CUDA context, cuBLAS, graph captures and desktop compositor. The default reserve is too small on 8 GB WDDM machines and mid-generation KV growth fails; 1536 MiB is the measured fix. The three flags are a set; do not run the pool without the reserve. |
| `--max-context 262144` | The full trained context. Free at load; you only pay for what a session actually reaches. |
| `--threads 7` | One worker per masked core (below), leaving one masked core for the host loop and GPU driver threads. |
| `mtp: false` | The embedded MTP drafter only drafts greedy requests; agent traffic is sampled, so it never engages and its ~1 GB of VRAM is pure waste for this workload. Revisit if you serve mostly greedy traffic. |
| `sampling` block | **The greedy trap.** With drafting active, a request that omits all sampling parameters decodes *greedy* so drafts stay engaged. Agents typically omit sampling params, so without this block your traffic silently decodes greedy, and Qwen4 degrades badly under greedy (repetition, loopiness, path errors - it looks like the model is broken). The block pins the model-card values (temp 1.0, top_p 0.95, top_k 20) as server-side defaults; explicit request fields still win. Symptom if you forget it: output that is "completely lobotomized" compared to what the model should do. |

## Step 4 - Patch the launcher port

Setup generates `run-qwen4-gsq-iq3_xxs.bat` with an explicit `--port` argument (default 8080). **The bat's `--port` overrides the config's `port` key.** If you want 1234 (as in this guide), patch the bat:

```powershell
(Get-Content "terminal\run-qwen4-gsq-iq3_xxs.bat") -replace '"--port" "8080"', '"--port" "1234"' | Set-Content "terminal\run-qwen4-gsq-iq3_xxs.bat"
```

Newer setup versions quote every argument (the pattern above matches the quoted shape); older ones do not, in which case replace `--port 8080` instead. If your client gets `ECONNREFUSED` on the port you expected, this bat flag is the first thing to check.

Start the server with the bat. First load takes one to three minutes (mmap of ~56 GB); that is normal.

## Step 5 - (Optional, measured win) CPU affinity

On the reference machine, pinning the engine to a core-0-free mask is worth real decode speed: Windows schedules the engine's CPU-expert workers across all cores including the 2.5 GHz low-power ones, and GPU driver DPC latency lives on core 0. The measured mask is `0x3FC` (logical cores 2-9, leaving 0-1 free):

```powershell
$p = Get-Process strata-poly -ErrorAction Stop
$p.ProcessorAffinity = [IntPtr]0x3FC
$p.ProcessorAffinity   # read back: 1020 decimal = 0x3FC
```

Apply it after every engine start (a watcher script that polls for a new `strata-poly` process and sets the mask is a few lines of PowerShell). Adjust the mask to your own topology: the goals are (1) never include core 0, (2) prefer your bandwidth-richest cores for the memory-bound expert GEMMs.

## Step 6 - Install verbatim-guard

From this repository:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-guard.ps1 -PolyStrataRoot "C:\path\to\PolyStrata"
```

The script copies the guard into `<PolyStrata root>\verbatim-guard\`, builds it a dedicated venv (seeded from PolyStrata's python), installs `aiohttp` + `rapidfuzz`, and runs the 25-case selftest. It fails closed: if the selftest does not pass, it tells you and you do not start it.

Check `verbatim-guard\config.json`:

```json
{
  "mode": "enforce",
  "annotate": true,
  "bypass_sentinel": false,
  "fuzzy_threshold": 0.9,
  "listen": "127.0.0.1:1235",
  "upstream": "http://127.0.0.1:1234"
}
```

`listen`/`upstream` must match your ports. Then start it:

```powershell
.\verbatim-guard\start-guard.bat
```

Keep the window open; it relaunches the guard 5 s after any exit. To have it at logon, put a shortcut to `start-guard.bat` (minimized) in your Startup folder (`shell:startup`); no admin rights needed.

## Step 7 - Point your client at the guard

Base URL: `http://127.0.0.1:1235/v1`. Model name: whatever the server declares (check `http://127.0.0.1:1235/v1/models`; the guard forwards everything, including model listing, byte-identical). If the client runs on another machine, set `"listen": "0.0.0.0:1235"` in the guard's config.json and open the port in Windows Firewall, only on a LAN you trust.

## One-click stack launchers (optional)

Three launchers turn the stack into a double-click:

1. `<PolyStrata root>\start-all.bat` - idempotent full-stack launcher. Checks both ports, starts only what is down (server bat on 1234, guard bat minimized on 1235), then polls both for up to 5 minutes and pauses with a warning if either never answers.
2. `<Desktop>\run-qwen4-gsq-iq3_xxs.bat` - a 3-line forwarder to `start-all.bat` using an absolute path.
3. `<Startup>\polystrata-stack-launcher.cmd` - the same forwarder in the Startup folder, so the stack comes up at logon. No admin rights needed (registering a scheduled task at ONLOGON requires elevation; the Startup folder does not).

Generate all three with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\make-launchers.ps1 -PolyStrataRoot "C:\path\to\PolyStrata"
```

The generator fails closed (both target bats must already exist), backs up anything it overwrites into `update-work\`, writes ASCII, and verifies every file by re-reading it line by line. Pass `-TerminalBatName` if your server bat has a different name.

Hard-won rules for generated launchers, from an observed failure:

- **Never emit a long absolute-path literal on one generated line.** A forwarder whose `start` line was split by a line break inside the path made cmd run `start ""` (which opens Explorer at the current folder) followed by the bare directory path (which opens Explorer at that folder): the launcher "opens Windows Explorer" instead of starting anything. Build paths by concatenation and keep generated lines short.
- **Verify by re-reading.** A launcher that was never re-read after writing is unverified, whatever the writer reported.
- **Resolve the Desktop and Startup folders with `[Environment]::GetFolderPath(...)`**, not hardcoded paths: the Desktop is frequently OneDrive-redirected.
- **The bat's `--port` overrides the config's `port` key** (step 4), so a regenerated server bat can silently move the server back to 8080; re-check after any setup or update run.

## Verify the stack

1. Server up: `http://127.0.0.1:1234/health` returns ok, and the startup log's ready line shows context 262144.
2. Pool claim line in the server log, something like: `VRAM pool: 3210 MiB claimed for the run (the card had 4794 MiB free; margin left outside it 1536 MiB)`. Arithmetic: claim = free-at-claim minus reserve. If the margin is not your configured reserve, the flags did not take.
3. Guard up: `http://127.0.0.1:1235/v1/models` returns the same list as 1234.
4. Guard selftest: `verbatim-guard\.venv\Scripts\python.exe verbatim-guard\guard.py --selftest` prints 25 PASS lines.
5. GPU state: `powershell -File tools\gpu-probe.ps1` (per-process dedicated/shared split, RAM, server health).
6. End to end: send a chat request whose system or user text contains a nested date path, ask the model to read that path with a tool, and watch `verbatim-guard\logs\guard-YYYYMMDD.jsonl` for a `repaired` line.

## verbatim-guard: design and rules

The guard's job is narrow on purpose: repair date-separator flattening in tool-call arguments, using only evidence already present in the request, and touch nothing else.

Corpus and provenance:

- **Trusted sources** (the corpus): system messages, user messages, tool results, tool descriptions. **Assistant messages are never corpus sources.** This is load-bearing: the model's own flattened prose must not become "evidence" for flattening, or the guard will rewrite correct paths in the wrong direction (that exact failure shipped in v1 and is why v2 exists).

Decision rules, in order:

1. **Flag skip**: tokens starting with `-` (CLI flags) are never repaired. `-name` must never become `/name`.
2. **Candidate alignments**: exact (separator-normalized equality), prefix-boundary (a bare directory token `ls mails/2026-04-08/` repaired from full file-path evidence `mails/2026/04/08/x.md`), and suffix-boundary (an absolute token repaired from relative evidence).
3. **Date gate**: a repair fires only when at least one differing character is a separator-vs-separator swap *inside a date-shaped digit group* of the alternative. Non-date identifier edits never happen, whatever the corpus contains.
4. **Attestation / earliest-wins**: if any candidate equals the token's own spelling, the token is attested by trusted evidence, and a contradicting alternative must be strictly older than both the attestation and the token's first raw occurrence in the corpus. This is what stops an ENOENT error echo from outvoting a correct earlier spelling.
5. **Ambiguity passes**: two or more distinct alternatives means no repair.
6. **Line-range tails** (`:1-80`, `:45`) are split off before matching and restored after.
7. **Fail-open everywhere**: non-JSON args pass through, any exception passes the raw response, requests are forwarded byte-identical, and only `POST /v1/chat/completions` tool-call arguments are ever transformed. Fuzzy matching (rapidfuzz, if installed) is flag-only, never repairs.

Streaming is handled by buffering only `tool_calls` deltas; content and reasoning deltas forward as they arrive. When the stream ends, the guard re-emits one repaired full-arguments chunk, an annotation delta, then the held finish/usage chunks and `[DONE]`, with correct SSE framing.

Operational features:

- **annotate** (on): each repaired response gains a content suffix like `[verbatim-guard: repaired 1 identifier(s) in tool args: mails/2026-04-08/... -> mails/2026/04/08/...]`. It rides into the conversation history organically, at zero prefix-cache cost.
- **mode**: `enforce` (repair) or `shadow` (log `would_repair` lines, change nothing). Start in shadow if you want to measure the flattening rate on your traffic before trusting repairs.
- **Logs**: `logs/guard-YYYYMMDD.jsonl`, one summary line per request (`kind: request`, stream, mode, repair count) plus one line per repair (`kind: repaired`, token, alternative), fuzzy flags and errors; 30 days kept. These logs are also the measurement instrument: they tell you the real flattening frequency of your workload.
- **Raw bypass**: send the header `X-Verbatim-Guard: off` on a request to skip the guard for that request. (A `[verbatim-guard: raw]` end-of-content sentinel also exists, off by default: `bypass_sentinel` in config.)
- **Selftest**: 25 embedded cases including the three live regressions that shaped v2 (flag rewrites, wrong-direction repair, prefix hole). Run it after any edit to guard.py.

Known scope limits (by design): paths with no evidence in the corpus cannot be repaired (the model can invent directories no rule can guess); prose outside tool arguments is never touched; and the guard repairs only the separator shape of dates, not the dates themselves.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `not enough VRAM to grow the attention cache` mid-generation | The pool reserve is too small for your card/desktop. Raise `--vram-reserve-mib` (1536 is the measured value on 8 GB with a compositor holding ~1.2 GB). The three pool flags are a set. |
| Client gets `ECONNREFUSED` on the port you configured | The generated bat's `--port` overrides the config's `port` key. Patch the bat (step 4). |
| Output is repetitive, degraded, makes uncharacteristic errors | Missing sampling block: your traffic is decoding greedy (step 3). This is the single most common way this stack "breaks". |
| Decode slower than the table above at depth | Expected: decode decays with context. Check expert cache hit in the server log; if it collapsed, something evicted the pool (another GPU app, desktop compositor creep). |
| Guard not answering on 1235 | The bat window was closed, or the venv is missing. Re-run `start-guard.bat`; check `logs\guard-out.log`. |
| Port 1235 already in use | Another service took it. Change `listen` in config.json and the client base URL together. |
| Repairs you did not expect | Check the jsonl log lines first; if a repair looks wrong, file it with the log line. Shadow mode (`"mode": "shadow"`) lets you observe without effect. |

## References

- [PolyStrata](https://github.com/simplexai-labs/PolyStrata) - the engine project (MIT).
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) - the model.
- [ISTA-DASLab GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) - the quantization used here; method paper: [arXiv 2604.18556](https://arxiv.org/abs/2604.18556).
- [HF discussion #166](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/166) - the date-path flattening defect, confirmed on hosted BF16.
- [url-date-slash-restore](https://github.com/Harry-2546/url-date-slash-restore) - the URL-flavor sibling of this defect.
- [arXiv 2505.16088](https://arxiv.org/abs/2505.16088) - BPE date fragments and internal canonical date forms (the mechanism).
- [arXiv 2607.16072](https://arxiv.org/abs/2607.16072) - verbatim copying as a decoding-time control problem (why prompts do not fix it).
- [arXiv 2610.28393](https://arxiv.org/abs/2610.28393) - copy-constrained decoding, the theoretical end-state fix (needs engine access this stack does not have).

## License

MIT. See [LICENSE](LICENSE).
