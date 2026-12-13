"""Check both model providers before a long run: OpenCode quota and OpenAI credit.

OpenCode Zen Go: GET /zen/go/v1/usage reports three nested windows — rolling
(5h), weekly, and monthly. Any one of them at 100% blocks inference, which
surfaces as HTTP 429 mid-run. The quota is shared across the workspace, so
other people's usage moves it too.

OpenAI: the account is prepaid. When the credit runs out every call returns
429 `insufficient_quota` and Engram still "finishes" a run, with every answer
"The answer generator is temporarily unavailable" (run locomo-1209020655,
2026-12-09). OpenAI has no balance endpoint for ordinary API keys, so the only
reliable check is one tiny request per model (about 10 tokens in, at most 16
out: a fraction of a cent). Tested: every OpenAI model the Engram config uses
(core_model / frontier_llm with an api.openai.com base) and the two official
judges (gpt-4o-mini for LoCoMo J, gpt-4o for LongMemEval). The key is never
printed, only its last 4 characters (as OpenAI's own dashboard shows it).

    python benchmarks/check_quota.py               # both providers
    python benchmarks/check_quota.py --no-openai   # OpenCode only
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envfile import _CANDIDATES, load_env_file  # noqa: E402
from judge import (  # noqa: E402
    API_KEY_ENVS,
    DEFAULT_BASE,
    LONGMEMEVAL_OFFICIAL_JUDGE,
    MEM0_OFFICIAL_JUDGE,
    judge_api_key,
)

USAGE_URL = DEFAULT_BASE.rstrip("/") + "/usage"
OPENAI_BASE = "https://api.openai.com/v1"
OPENAI_BILLING_URL = "https://platform.openai.com/settings/organization/billing"
OFFICIAL_JUDGES = (
    (MEM0_OFFICIAL_JUDGE, "official LoCoMo J grading (score --official-judge)"),
    (LONGMEMEVAL_OFFICIAL_JUDGE, "official LongMemEval grading (lme-score)"),
)


# -- OpenCode ---------------------------------------------------------------

def fetch_usage(api_key: str, *, timeout_s: float = 20.0) -> dict:
    resp = httpx.get(USAGE_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s)
    resp.raise_for_status()
    return resp.json().get("usage", {})


def blocked_windows(usage: dict) -> list[str]:
    """Windows currently blocking inference (100% / rate-limited)."""
    blocked = []
    for name, info in usage.items():
        if not isinstance(info, dict):
            continue
        if info.get("status") == "rate-limited" or (info.get("percent") or 0) >= 100:
            blocked.append(name)
    return blocked


def format_usage(usage: dict) -> str:
    now = datetime.now(timezone.utc)
    lines = []
    for name, info in usage.items():
        if not isinstance(info, dict):
            continue
        pct = int(info.get("percent") or 0)
        filled = min(20, pct // 5)
        bar = "#" * filled + "." * (20 - filled)
        status = info.get("status", "?")
        left = ""
        raw_reset = info.get("resetsAt")
        if raw_reset:
            try:
                dt = datetime.fromisoformat(str(raw_reset).replace("Z", "+00:00"))
                delta = dt - now
                if delta.total_seconds() > 0:
                    days, rem = divmod(int(delta.total_seconds()), 86400)
                    hours = rem // 3600
                    left = f"  resets in {days}d {hours}h"
            except ValueError:
                pass
        flag = "  <-- BLOCKING" if status == "rate-limited" or pct >= 100 else ""
        lines.append(f"  {name:<9} [{bar}] {pct:>3}%  {status}{left}{flag}")
    return "\n".join(lines) or "  (no usage data returned)"


# -- OpenAI -----------------------------------------------------------------

def engram_openai_models(config_path: str | Path | None = None) -> dict[str, list[str]]:
    """{model: [roles]} for every Engram model the config sends to api.openai.com.

    Reads the config file itself (ENGRAM_CONFIG_PATH, which scripts/local.ps1
    and scripts/local.sh pin to config.local.yaml): the running API reports
    model names but not where they are hosted.
    """
    path = Path(config_path or os.environ.get("ENGRAM_CONFIG_PATH") or "config.local.yaml")
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    models: dict[str, list[str]] = {}
    for section, role in (("core_model", "Engram storing + planning"),
                          ("frontier_llm", "Engram answers")):
        m = cfg.get(section) or {}
        base = str(m.get("api_base") or "")
        on_openai = "api.openai.com" in base or (m.get("provider") == "openai" and not base)
        if on_openai and m.get("model_path"):
            models.setdefault(str(m["model_path"]), []).append(role)
    return models


def openai_key() -> str | None:
    """The key the harness and Engram use: the environment (local.ps1 / local.sh
    load .env.local into it), else the first env file holding it (as find_env_value)."""
    files = openai_key_files()
    return os.environ.get("OPENAI_API_KEY") or (files[0][2] if files else None)


def openai_key_files() -> list[tuple[str, str, str]]:
    """(file, last 4 characters, key) for every env file that holds OPENAI_API_KEY."""
    found = []
    for c in _CANDIDATES:
        p = Path(c)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == "OPENAI_API_KEY" and value.strip():
                key = value.strip().strip('"').strip("'")
                found.append((str(p.resolve()), key[-4:], key))
                break
    return found


def probe_openai(api_key: str, model: str, *, timeout_s: float = 30.0) -> tuple[str, str]:
    """One tiny request. Returns (state, message); state is "ok", "busy"
    (a passing rate limit, not blocking) or "blocked"."""
    try:
        resp = httpx.post(
            f"{OPENAI_BASE}/responses",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "input": "Reply with OK.", "max_output_tokens": 16,
                  "store": False},
            timeout=timeout_s,
        )
    except httpx.HTTPError as err:
        return "blocked", f"cannot reach OpenAI ({type(err).__name__})"
    if resp.status_code == 200:
        return "ok", "works"
    try:
        err = resp.json().get("error") or {}
    except ValueError:
        err = {}
    code = str(err.get("code") or "")
    kind = str(err.get("type") or "")
    if resp.status_code == 429 and ("insufficient_quota" in (code, kind)
                                    or code == "credit_balance_exhausted"):
        return "blocked", f"NO CREDIT left on the OpenAI account ({code or kind})"
    if resp.status_code == 429:
        return "busy", "rate limit at this moment (busy, not out of credit)"
    if resp.status_code == 401:
        return "blocked", "key rejected (wrong, mistyped or revoked key)"
    if resp.status_code in (403, 404) or code == "model_not_found":
        return "blocked", f"this key may not use this model ({code or resp.status_code})"
    return "blocked", f"HTTP {resp.status_code} {code or kind}".strip()


def openai_preflight(*, include_judges: bool = False, verbose: bool = True) -> list[str]:
    """Test the OpenAI models in use; return one message per blocking problem.

    Without include_judges only the Engram models of the config are tested (a
    benchmark run's pre-flight); with it, the official judges too.
    """
    models = {m: list(r) for m, r in engram_openai_models().items()}
    if include_judges:
        for m, role in OFFICIAL_JUDGES:
            models.setdefault(m, []).append(role)
    if not models:
        if verbose:
            print("  no Engram model runs on OpenAI in this config; nothing to test")
        return []
    key = openai_key()
    if not key:
        return [f"OPENAI_API_KEY not found (needed for: {', '.join(sorted(models))})"]
    problems = []
    for model, roles in models.items():
        state, msg = probe_openai(key, model)
        if verbose:
            mark = {"ok": "ok     ", "busy": "busy   "}.get(state, "BLOCKED")
            print(f"  {mark} {model:<26} {msg}   <- {', '.join(roles)}")
        if state == "blocked":
            problems.append(f"{model}: {msg}")
    if verbose and any("NO CREDIT" in p for p in problems):
        print(f"  -> add credit: {OPENAI_BILLING_URL}")
    return problems


def report_openai() -> list[str]:
    print(f"OpenAI ({OPENAI_BASE})\n")
    files = openai_key_files()
    if files:
        for path, last4, _ in files:
            print(f"  key in {path}: ...{last4}")
        if len({k for _, _, k in files}) > 1:
            print("  WARNING: these files hold DIFFERENT keys. local.ps1 / local.sh "
                  "commands use .env.local; put the same key in every file.")
    used = os.environ.get("OPENAI_API_KEY")
    if used:
        print(f"  key in use (environment, loaded from .env.local): ...{used[-4:]}")
    print()
    return openai_preflight(include_judges=True)


# -- main -------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="OpenCode quota + OpenAI credit check.")
    p.add_argument("--no-openai", action="store_true",
                   help="skip the OpenAI test calls (OpenCode quota only)")
    args = p.parse_args(argv)
    load_env_file()
    problems: list[str] = []

    key = judge_api_key()
    print(f"OpenCode Zen Go quota ({USAGE_URL})\n")
    if not key:
        problems.append(f"OpenCode: none of {', '.join(API_KEY_ENVS)} found in env or .env")
    else:
        try:
            usage = fetch_usage(key)
            print(format_usage(usage))
            blocked = blocked_windows(usage)
            if blocked:
                problems.append(f"OpenCode: {', '.join(blocked)} limit reached - inference will 429")
        except httpx.HTTPError as err:
            problems.append(f"OpenCode: could not fetch usage ({err})")

    if not args.no_openai:
        print()
        problems += [f"OpenAI: {x}" for x in report_openai()]

    print()
    if problems:
        for x in problems:
            print(f"BLOCKED: {x}")
        return 1
    print("OK: OpenCode quota available" + ("." if args.no_openai else
                                             " and OpenAI models answer."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
