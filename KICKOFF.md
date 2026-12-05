# How to open this in Claude Code

1. Open a terminal in this folder (`sidecar/`).
2. (Optional, if you also use Cursor) copy the rules so both tools share them:
   `mkdir -p .cursor/rules && cp CLAUDE.md .cursor/rules/sidecar.mdc`
3. Start Claude Code:  `claude`
4. Paste the kickoff prompt below verbatim.

---

## Kickoff prompt (paste this)

Read CLAUDE.md completely, including the §0 scope guardrail. This is a
non-offensive negotiation-reasoning + observability build; the repos under
./_out_of_scope/ are parked and must not be wired in.

Then inspect the top-level structure and key entrypoints of ./emomas and
./cairn so you know the exact real file paths and dependencies.

Do NOT write any code yet. Instead:
1. Confirm any path mismatches or missing files (.env, prompts, certs/keys for
   the ring HMAC) we need before building.
2. Propose your exact file-by-file plan for Phase 1 (proto/ring.proto —
   already drafted, review it; docker-compose.sidecar.yml with the isolated
   networks and standalone cairn-server; disabled dispatcher).
3. Confirm the build introduces no exploitation, no remote attack workers, and
   no remote_egress network.
4. Wait for my approval before creating or editing files.

---

## Working tips
- One phase per session. Run `/compact` after each phase to keep context sharp.
- If you change a model name, port, or path mid-build, tell Claude Code:
  "Update CLAUDE.md with that decision before moving on."
- If you ever feel the design needs ARTEX/Strix/HexStrike/PentAGI back, that is
  the signal to stop — those are out of scope by design, not by oversight.
