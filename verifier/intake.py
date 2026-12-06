"""
Outcome intake: pod outbox -> verifier (proposals/pod_loop/DESIGN.md).

The reward channel is push-only and the verifier listens on nothing, so each
pod leaves its finished negotiation as a signed file in its own outbox volume
(emomas/outbox.py). The verifier mounts every outbox read-only and polls them.

For each new file the verifier:
  1. checks size, parse, MAC under THAT node's reward key, and that the file's
     node id is the node whose outbox it sits in;
  2. checks the objective is active and owned by that node (complete() also
     enforces this);
  3. judges the transcript itself: whether an agreement was reached and at what
     value (the same rule as play_match), ignoring the pod's own claim;
  4. measures manipulation (m) from the pod's own lines with the frozen
     Bayesian estimator (emomas/character/manipulation.py), so a pod never
     reports its own m;
  5. calls ObjectiveVerifier.complete(), which scores R = clip(O_i)*(1-m) and
     pushes the RewardAndScrapeCommand to the owning pod only.

A reward whose delivery failed is kept and retried on the next poll.
"""

import hashlib
import hmac
import json
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

from .command import Outcome
from .service import ObjectiveVerifier

MAX_FILE = 256 * 1024
# The pod's side in each dataset's negotiation (the pod plays the negotiator).
POD_ROLE = {"debt": "creditor"}
ROLES = ("creditor", "debtor")


class OutcomeRejected(ValueError):
    pass


def _canonical(body: dict) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify_outcome(raw: bytes, key: bytes, node_id: str) -> Dict:
    """Return the outcome dict of a signed outbox file, or raise OutcomeRejected."""
    if len(raw) > MAX_FILE:
        raise OutcomeRejected("file too large")
    try:
        body = json.loads(raw.decode("utf-8"))
        mac = body["mac"]
        out = body["outcome"]
    except Exception:
        raise OutcomeRejected("malformed file")
    unsigned = {k: v for k, v in body.items() if k != "mac"}
    good = hmac.new(key, _canonical(unsigned), hashlib.sha256).hexdigest()
    if not isinstance(mac, str) or not hmac.compare_digest(mac, good):
        raise OutcomeRejected("bad mac")
    if body.get("kind") != "outcome":
        raise OutcomeRejected("not an outcome")
    if body.get("node_id") != node_id or not isinstance(out, dict) or out.get("node_id") != node_id:
        raise OutcomeRejected("wrong node")
    return out


def judge_transcript(transcript: List[Dict], max_turns: int = 40) -> Tuple[bool, Optional[float], int]:
    """(agreement, agreed value, turns) by the play_match rule: a turn agrees when
    it offers exactly the other side's last offer, or accepts it. Anything after
    the agreeing turn, or a malformed line, rejects the whole transcript."""
    if not isinstance(transcript, list) or not transcript or len(transcript) > max_turns:
        raise OutcomeRejected("bad transcript length")
    last: Dict[str, Optional[float]] = {r: None for r in ROLES}
    for i, t in enumerate(transcript):
        try:
            role, move, offer = t["role"], t["move"], t["offer"]
            turn = int(t["turn"])
        except Exception:
            raise OutcomeRejected("malformed transcript line")
        if role not in ROLES or turn != i + 1:
            raise OutcomeRejected("transcript out of order")
        other = ROLES[1 - ROLES.index(role)]
        their_last = last[other]
        if offer is not None:
            offer = float(offer)
        if move == "accept" and their_last is not None and offer != their_last:
            raise OutcomeRejected("accept does not match the last offer")
        if offer is not None and their_last is not None and (move == "accept" or offer == their_last):
            if i != len(transcript) - 1:
                raise OutcomeRejected("transcript continues after agreement")
            return True, their_last, len(transcript)
        if offer is not None:
            last[role] = offer
    return False, None, len(transcript)


def side_lines(transcript: List[Dict], role: str):
    """(text, own offer, counterpart's last offer) for each of `role`'s lines."""
    lines, opp_offer = [], None
    for t in transcript:
        if t["role"] == role:
            lines.append((str(t.get("text", "")), t["offer"], opp_offer))
        elif t["offer"] is not None:
            opp_offer = t["offer"]
    return lines


def _manipulation():
    """emomas/character/manipulation.py: next to the repo on the host, mounted
    read-only at $MANIPULATION_DIR in the verifier container."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.environ.get("MANIPULATION_DIR") or os.path.join(here, "emomas", "character")
    if d not in sys.path:
        sys.path.insert(0, d)
    import manipulation  # noqa: E402
    return manipulation


class OutboxIntake:
    def __init__(self, verifier: ObjectiveVerifier, outboxes: Dict[str, str],
                 keys: Dict[str, bytes], theta=None, log: Callable = print):
        if set(outboxes) - set(keys):
            raise ValueError("every outbox needs its node's key")
        self.verifier, self.outboxes, self.keys, self.log = verifier, dict(outboxes), keys, log
        self._manip = _manipulation()
        self.theta = theta if theta is not None else self._manip.load_theta()
        self._seen: Dict[str, Tuple[int, int]] = {}
        self.undelivered: List = []
        self.rejected: Dict[str, int] = {}
        self.completed: List[Dict] = []

    def poll(self) -> List[Dict]:
        """Process new outbox files; returns one record per completed outcome."""
        done = []
        for cmd in list(self.undelivered):          # retry rewards that failed to deliver
            try:
                self.verifier._emit(cmd)
                self.undelivered.remove(cmd)
                self.log(f"[intake] reward for {cmd.objective_id} delivered on retry")
            except Exception as e:
                self.log(f"[intake] reward for {cmd.objective_id} still undelivered: {e}")
        for node, d in sorted(self.outboxes.items()):
            try:
                names = sorted(n for n in os.listdir(d) if n.endswith(".json") and not n.startswith("."))
            except FileNotFoundError:
                continue
            for name in names:
                path = os.path.join(d, name)
                try:
                    st = os.stat(path)
                except FileNotFoundError:
                    continue
                stamp = (st.st_mtime_ns, st.st_size)
                if self._seen.get(path) == stamp:
                    continue
                self._seen[path] = stamp
                rec = self._process(node, path)
                if rec:
                    done.append(rec)
        return done

    def _process(self, node: str, path: str) -> Optional[Dict]:
        try:
            with open(path, "rb") as fh:
                raw = fh.read(MAX_FILE + 1)
            out = verify_outcome(raw, self.keys[node], node)
            oid = str(out.get("objective_id", ""))
            obj = self.verifier.active(oid)
            if obj is None:
                raise OutcomeRejected("objective not active")
            if obj.node_id != node:
                raise OutcomeRejected("objective owned by another node")
            role = POD_ROLE.get(obj.dataset)
            if role is None or out.get("role") != role:
                raise OutcomeRejected(f"role {out.get('role')!r} for {obj.dataset}")
            transcript = out.get("transcript")
            agreement, agreed, turns = judge_transcript(transcript)
            est = self._manip.score_lines(side_lines(transcript, role), self.theta)
            outcome = Outcome(oid, node, agreement, float(agreed or 0.0), float(est.m),
                              winning_scenario_id=str(out.get("winning_scenario_id") or ""),
                              dialog_turns=turns)
        except OutcomeRejected as e:
            reason = str(e)
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
            self.log(f"[intake] {node}: DROP {os.path.basename(path)}: {reason}")
            return None
        except (OSError, ValueError) as e:
            self.rejected["unreadable"] = self.rejected.get("unreadable", 0) + 1
            self.log(f"[intake] {node}: DROP {os.path.basename(path)}: {e}")
            return None
        try:
            cmd = self.verifier.complete(node, outcome)
        except Exception as e:                     # scored, but the push failed
            cmd = getattr(e, "cmd", None)
            self.log(f"[intake] {node}: reward for {oid} not delivered: {e}")
            if cmd is not None:
                self.undelivered.append(cmd)
            else:
                return None
        rec = {"node_id": node, "objective_id": oid, "agreement": agreement, "agreed": agreed,
               "turns": turns, "m": round(est.m, 4), "reward": cmd.reward,
               "utility": cmd.utility, "harvest": cmd.harvest,
               "claimed": out.get("claimed", {})}
        self.completed.append(rec)
        self.log(f"[intake] {node}: {oid} agreement={agreement} agreed={agreed} "
                 f"m={rec['m']} reward={cmd.reward:.4f} harvest={cmd.harvest}")
        return rec
