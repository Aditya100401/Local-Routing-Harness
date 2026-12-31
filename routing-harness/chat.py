"""Minimal terminal chat through the routing harness.

Usage (run from routing-harness/, with the harness already serving on :8000):

    uv run python chat.py                   # auto routing
    uv run python chat.py force-small       # manual override
    uv run python chat.py force-large

Type a message, press Enter, read the reply. Ctrl+C or an empty line at the
prompt exits. Each turn prints which tier and model the harness routed to.
"""

import os
import sys

import httpx

HARNESS = os.environ.get("HARNESS_URL", "http://localhost:8000/v1/chat/completions")
VALID_MODELS = {"auto-router", "force-small", "force-large"}


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "auto-router"
    if model not in VALID_MODELS:
        sys.exit(f"unknown model {model!r}; choose one of {sorted(VALID_MODELS)}")

    print(f"harness: {HARNESS}\nmodel:   {model}\n(empty line or Ctrl+C to quit)\n")
    messages: list[dict[str, str]] = []
    # llama.cpp cold starts and the 27B's reasoning can both be slow.
    with httpx.Client(timeout=600) as client:
        while True:
            try:
                prompt = input("User: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt:
                break
            messages.append({"role": "user", "content": prompt})
            try:
                resp = client.post(HARNESS, json={"model": model, "messages": messages})
            except httpx.HTTPError as exc:
                print(f"  [harness unreachable: {exc}]\n")
                messages.pop()
                continue
            if resp.status_code != 200:
                print(f"  [error {resp.status_code}] {resp.text[:300]}\n")
                messages.pop()
                continue
            reply = resp.json()["choices"][0]["message"]["content"]
            tier = resp.headers.get("x-routed-tier", "?")
            routed = resp.headers.get("x-routed-model", "?")
            print(f"Agent: {reply.strip()}\n")
            print(f"  [routed to {tier} -> {routed}]\n")
            messages.append({"role": "assistant", "content": reply})
    print("bye")


if __name__ == "__main__":
    main()
