"""Images in a request to an OpenAI-compatible endpoint: what is sent, and what is cached."""

import base64
from types import SimpleNamespace as NS
from typing import Any

import pytest

from harness.llm import CostLog, OpenAICompatLLM, ResponseCache

PNG, OTHER = b"\x89PNG one", b"\x89PNG two"


class _Client:
    """Records what each API was sent and answers "ok"."""

    def __init__(self) -> None:
        self.chats: list[dict[str, Any]] = []
        self.background: list[dict[str, Any]] = []
        self.chat = NS(completions=NS(create=self._chat))
        self.responses = NS(create=self._respond)

    def _chat(self, **kwargs: Any) -> NS:
        self.chats.append(kwargs)
        usage = NS(prompt_tokens=7, completion_tokens=1)
        return NS(choices=[NS(message=NS(content="ok"), finish_reason="stop")], usage=usage)

    def _respond(self, **kwargs: Any) -> NS:
        self.background.append(kwargs)
        usage = NS(input_tokens=7, output_tokens=1)
        return NS(id="r1", status="completed", output_text="ok", usage=usage)


def _llm(tmp_path, tier: str | None = None) -> tuple[OpenAICompatLLM, _Client]:
    client = _Client()
    cache, cost = ResponseCache(tmp_path / "cache.sqlite"), CostLog(tmp_path / "cost.jsonl")
    return OpenAICompatLLM(cache, cost, client, base_url="http://x", service_tier=tier), client


def _url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def test_a_request_without_images_is_sent_and_cached_as_it_always_was(tmp_path) -> None:
    llm, client = _llm(tmp_path)
    first = llm.complete(model="m", system="s", prompt="p")
    again = llm.complete(model="m", system="s", prompt="p")
    assert not first.from_cache and again.from_cache and len(client.chats) == 1
    assert client.chats[0]["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "p"},
    ]


def test_images_go_between_the_prompt_and_what_follows_them(tmp_path) -> None:
    llm, client = _llm(tmp_path)
    llm.complete(model="m", system="s", prompt="before", images=[PNG, OTHER], after_images="after")
    assert client.chats[0]["messages"][1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": _url(PNG)}},
            {"type": "image_url", "image_url": {"url": _url(OTHER)}},
            {"type": "text", "text": "after"},
        ],
    }


def test_a_background_request_carries_the_same_images(tmp_path) -> None:
    llm, client = _llm(tmp_path, tier="flex")
    llm.complete(model="m", system="s", prompt="before", images=[PNG], after_images="after")
    sent = client.background[0]
    assert sent["instructions"] == "s" and sent["background"] is True
    assert sent["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "before"},
                {"type": "input_image", "image_url": _url(PNG)},
                {"type": "input_text", "text": "after"},
            ],
        }
    ]
    llm.complete(model="m", system="s", prompt="plain")
    assert client.background[1]["input"] == "plain"


def test_the_cache_tells_images_and_the_text_after_them_apart(tmp_path) -> None:
    llm, client = _llm(tmp_path)

    def ask(**kwargs: Any) -> bool:
        return llm.complete(model="m", system="s", prompt="p", **kwargs).from_cache

    assert not ask(images=[PNG], after_images="a")
    assert ask(images=[PNG], after_images="a")
    assert not ask(images=[OTHER], after_images="a")
    assert not ask(images=[PNG], after_images="b")
    assert not ask()
    assert len(client.chats) == 4


def test_images_do_not_go_with_a_schema_or_without_themselves(tmp_path) -> None:
    llm, _ = _llm(tmp_path)
    with pytest.raises(ValueError, match="schema"):
        llm.complete(model="m", system="s", prompt="p", images=[PNG], schema={"type": "object"})
    with pytest.raises(ValueError, match="after_images"):
        llm.complete(model="m", system="s", prompt="p", after_images="a")


def test_a_caption_goes_right_before_its_image_in_either_api_and_in_the_cache_key(tmp_path) -> None:
    kw = {"model": "m", "system": "s", "prompt": "before", "after_images": "after"}
    llm, client = _llm(tmp_path)
    llm.complete(**kw, images=[PNG, OTHER], captions=["one:", "two:"])
    assert client.chats[0]["messages"][1]["content"] == [
        {"type": "text", "text": "before"},
        {"type": "text", "text": "one:"},
        {"type": "image_url", "image_url": {"url": _url(PNG)}},
        {"type": "text", "text": "two:"},
        {"type": "image_url", "image_url": {"url": _url(OTHER)}},
        {"type": "text", "text": "after"},
    ]
    # Other captions are another request; no captions is the request it was before them.
    assert not llm.complete(**kw, images=[PNG, OTHER], captions=["one:", "2:"]).from_cache
    assert not llm.complete(**kw, images=[PNG, OTHER]).from_cache
    assert llm.complete(**kw, images=[PNG, OTHER], captions=["one:", "two:"]).from_cache

    flex, client = _llm(tmp_path / "flex", tier="flex")
    flex.complete(**kw, images=[PNG], captions=["one:"])
    assert client.background[0]["input"][0]["content"] == [
        {"type": "input_text", "text": "before"},
        {"type": "input_text", "text": "one:"},
        {"type": "input_image", "image_url": _url(PNG)},
        {"type": "input_text", "text": "after"},
    ]
    with pytest.raises(ValueError, match="captions"):
        llm.complete(**kw, images=[PNG], captions=["one:", "two:"])
