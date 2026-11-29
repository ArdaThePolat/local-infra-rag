from irag.answer import NOT_FOUND, answer, answer_without_context, is_refusal
from irag.config import LLMConfig
from irag.llm import ChatResult
from irag.store import Hit


class FakeChat:
    def __init__(self, reply):
        self.cfg = LLMConfig(base_url="http://x", model="fake")
        self.reply = reply
        self.messages = None

    def chat(self, messages):
        self.messages = messages
        return ChatResult(self.reply, "", 0.1, 5, "stop")


def test_baseline_sends_no_excerpts_and_detects_refusal():
    chat = FakeChat(NOT_FOUND)
    a = answer_without_context("What is the queue name?", chat)
    assert a.not_found and a.sources == [] and a.cited == []
    assert "Excerpts" not in chat.messages[1]["content"]


def test_rag_answer_checks_citations():
    hit = Hit(id=1, source="demo", path="a.tf", start=1, end=3, kind="block", symbol="x", env="", text="name = \"q\"")
    a = answer("queue name?", [hit], FakeChat("It is q [1][4]."))
    assert a.cited == [1] and a.invalid_citations == [4] and not a.not_found


def test_is_refusal_reads_first_sentence_only():
    assert is_refusal("The excerpts do not contain this. Maybe X.")
    assert not is_refusal("It is 5 [1]. The excerpts do not contain the rest.")


def test_plain_baseline_has_no_system_prompt():
    chat = FakeChat("It is probably 3.")
    a = answer_without_context("How many retries?", chat, plain=True)
    assert [m["role"] for m in chat.messages] == ["user"] and not a.not_found
