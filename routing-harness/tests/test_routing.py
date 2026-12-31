import pytest

from app.classifiers.base import RouteDecision
from app.config import RoutingConfig
from app.routing.annotate import badge, prefix_completion
from app.routing.cache import RouteCache, turn_key
from app.routing.decide import decide, latest_user_prompt
from app.routing.override import MODEL_IDS, forced_tier

from .conftest import SpyClassifier


def user(text):
    return {"role": "user", "content": text}


# --- decide ---


class TestLatestUserPrompt:
    def test_string_content(self):
        assert (
            latest_user_prompt([user("a"), {"role": "assistant", "content": "b"}, user("c")]) == "c"
        )

    def test_list_of_parts(self):
        parts = [
            {"type": "text", "text": "hello"},
            {"type": "image_url"},
            {"type": "text", "text": "x"},
        ]
        assert latest_user_prompt([user(parts)]) == "hello  x"

    def test_no_user_message(self):
        assert latest_user_prompt([{"role": "system", "content": "s"}]) == ""
        assert latest_user_prompt([]) == ""

    def test_tool_role_last_still_finds_user(self):
        msgs = [
            user("q"),
            {"role": "assistant", "tool_calls": []},
            {"role": "tool", "content": "r"},
        ]
        assert latest_user_prompt(msgs) == "q"

    def test_null_content(self):
        assert latest_user_prompt([user(None)]) == ""


class TestDecide:
    @pytest.mark.parametrize(("action", "expected"), [("large", "large"), ("small", "small")])
    def test_low_confidence_policy(self, action, expected):
        spy = SpyClassifier(tier="small" if action == "large" else "large", confidence=0.4)
        tier, decision = decide(spy, RoutingConfig(low_confidence_action=action), [user("x")])
        assert tier == expected
        assert decision.tier == spy.tier  # raw classifier verdict is preserved

    def test_confident_decision_is_kept(self):
        tier, _ = decide(SpyClassifier("small", 0.9), RoutingConfig(), [user("x")])
        assert tier == "small"

    def test_threshold_boundary_is_not_low_confidence(self):
        policy = RoutingConfig(low_confidence_threshold=0.6)
        assert decide(SpyClassifier("small", 0.6), policy, [user("x")])[0] == "small"
        assert decide(SpyClassifier("small", 0.59), policy, [user("x")])[0] == "large"

    def test_classifier_receives_latest_user_prompt(self):
        spy = SpyClassifier()
        decide(spy, RoutingConfig(), [user("old"), user("new")])
        assert spy.prompts == ["new"]


# --- cache ---

DECISION = RouteDecision(tier="small", confidence=0.9, backend_name="t")


class TestCache:
    def test_miss_then_hit(self):
        cache = RouteCache()
        assert cache.get("k") is None
        cache.put("k", ("small", DECISION))
        assert cache.get("k") == ("small", DECISION)

    def test_key_stable_when_tool_messages_appended(self):
        base = [user("q")]
        loop = [
            *base,
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "r"},
        ]
        assert turn_key(base) == turn_key(loop)

    def test_key_changes_with_new_user_turn(self):
        a = [user("q")]
        b = [*a, {"role": "assistant", "content": "a"}, user("q2")]
        assert turn_key(a) != turn_key(b)

    def test_key_depends_on_content(self):
        assert turn_key([user("a")]) != turn_key([user("b")])

    def test_no_user_messages_does_not_crash(self):
        assert turn_key([]) == turn_key([{"role": "system", "content": "s"}])

    def test_lru_eviction_at_bound(self):
        cache = RouteCache(maxsize=2)
        for k in "ab":
            cache.put(k, ("small", DECISION))
        cache.get("a")  # refresh a; b is now least recently used
        cache.put("c", ("small", DECISION))
        assert cache.get("b") is None
        assert cache.get("a") is not None
        assert cache.get("c") is not None


# --- override ---


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("force-small", "small"),
        ("force-large", "large"),
        ("auto-router", None),
        ("gpt-4", None),
        ("", None),
        (None, None),
        (123, None),
    ],
)
def test_forced_tier(model, expected):
    assert forced_tier(model) == expected


def test_model_ids():
    assert MODEL_IDS == ["auto-router", "force-small", "force-large"]


# --- annotate ---


def test_badge_text():
    d = RouteDecision(tier="large", confidence=0.756, backend_name="t")
    assert badge("large", "big", d) == "*↳ routed to large — big (confidence 0.76)*\n\n"


class TestPrefixCompletion:
    def test_prefixes_normal_content(self):
        payload = {"choices": [{"message": {"content": "hi"}}]}
        prefix_completion(payload, "B: ")
        assert payload["choices"][0]["message"]["content"] == "B: hi"

    def test_empty_string_content_gets_badge(self):
        payload = {"choices": [{"message": {"content": ""}}]}
        prefix_completion(payload, "B")
        assert payload["choices"][0]["message"]["content"] == "B"

    def test_tool_call_payload_untouched(self):
        msg = {"content": None, "tool_calls": [{"id": "1"}]}
        payload = {"choices": [{"message": msg}]}
        prefix_completion(payload, "B")
        assert payload == {"choices": [{"message": {"content": None, "tool_calls": [{"id": "1"}]}}]}

    def test_no_content_key_untouched(self):
        payload = {"choices": [{"message": {"tool_calls": []}}]}
        prefix_completion(payload, "B")
        assert "content" not in payload["choices"][0]["message"]

    @pytest.mark.parametrize("payload", [{}, {"choices": []}, None, [], {"choices": [1]}])
    def test_malformed_payload_is_ignored(self, payload):
        prefix_completion(payload, "B")
