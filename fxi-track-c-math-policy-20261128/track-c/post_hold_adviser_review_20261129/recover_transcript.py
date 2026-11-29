"""Recover the completed GPT Pro answer from the original bridge's saved transcript."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "C:/Users/Ahmed/chatgpt-bridge")
import bridge


def digest(data):
    return sha256(data).hexdigest()


def save(name, data):
    with (HERE / name).open("xb") as stream:
        stream.write(data)


def main():
    old = HERE.parent / "taylor_opus_gptpro_review_20261129"
    previous = json.loads((old / "GPTPRO_RECEIPT.json").read_bytes())
    request = (HERE / "GPTPRO_REQUEST.md").read_bytes()
    submission = json.loads((HERE / "GPTPRO_SUBMISSION.json").read_bytes())
    package = json.loads((HERE / "PACKAGE.json").read_bytes())
    log = (HERE / "GPTPRO_STDERR.txt").read_text("utf-8-sig")
    proof = next(line for line in log.splitlines() if "proved selected immediately before send" in line)
    assert proof.endswith("gpt-6-astra -> 6 Pro / GPT-6 / Pro")
    for i, key in enumerate(("zip", "manifest"), 1):
        assert f"file ready ({i}/2): {Path(package[key]).name}" in log
    assert "all requested attachment chips individually ready; final full-set recheck passed" in log
    record_path = Path(re.search(r"response recovery record: ([^\r\n]+)", log)[1])
    assert record_path.resolve().is_relative_to((Path.home() / ".chatgpt-bot-profile/recovery").resolve())
    record_bytes = record_path.read_bytes()
    record = json.loads(record_bytes)
    assert record["status"] == "ambiguous_send" and record["workspace"] == submission["workspace"]
    assert record["conversation_url"] == previous["conversation_url"]
    assert record["submission_fingerprint"] == digest(submission["workspace"].encode() + b"\x1f" + request)
    assert digest(request) == submission["prompt_sha256"]
    snapshot_path = record_path.parent / "failure-dom.txt"
    snapshot_bytes = snapshot_path.read_bytes()
    assert snapshot_bytes == snapshot_path.read_bytes() and len(snapshot_bytes) < 65_536
    snapshot = snapshot_bytes.decode("utf-8")
    parsed = bridge._aria177_parse(snapshot)
    assert [row[0] for row in parsed["records"]] == ["user", "assistant", "user", "assistant"]
    assert parsed["records"][1][1] == previous["answer_sha256"]
    prompts = snapshot.split('    - heading "You said:" [level=4]')
    user_turn = prompts[-1].split('    - heading "ChatGPT said:" [level=4]')[0]
    assert " ".join(request.decode().split()) in " ".join(user_turn.split())
    assert all(Path(package[key]).name in user_turn for key in ("zip", "manifest"))
    baseline = {"conversation_url": record["conversation_url"], "records": parsed["records"][:2]}
    identity, answer = bridge._aria177_candidate(baseline, record["conversation_url"], snapshot)
    answer_bytes = answer.encode("utf-8")
    assert identity[2] == digest(answer_bytes) == parsed["records"][3][1]
    assert answer.completion_binding["new_role_count"] == 2 and answer.completion_binding["prior_role_count"] == 2
    assert "GBPUSD" in answer and "0.000602" in answer and 'button "Start Voice"' in snapshot
    renderer_path = HERE.parent / "market_math_independent_reviews_20261129/render_adviser_text.py"
    assert digest(renderer_path.read_bytes()) == "5d60e9dc456b122b94fc632575272ba75c4653db192d29f62c0665706f21d0ef"
    spec = spec_from_file_location("adviser_renderer", renderer_path)
    renderer = module_from_spec(spec)
    spec.loader.exec_module(renderer)
    save("GPTPRO_COMPLETION.aria.txt", snapshot_bytes)
    save("GPTPRO_RAW.txt", answer_bytes)
    save("GPTPRO.md", ("# GPT Pro recommendation\n\n" + renderer.render(answer).strip() + "\n").encode())
    receipt = dict(utc=datetime.now(timezone.utc).isoformat(), model="gpt-6-astra", intelligence="pro",
                   status="completed answer recovered from the original request's saved accessibility transcript",
                   original_bridge_status=record["status"], original_error=record["error"],
                   route_proof=proof, both_attachments_ready=True, same_turn_prompt_fully_matched=True,
                   submission_fingerprint=record["submission_fingerprint"], conversation_url=record["conversation_url"],
                   sent_utc=record["send_attempted_at_utc"], workspace=record["workspace"], package=package,
                   original_record_sha256=digest(record_bytes), original_failure_snapshot_sha256=digest(snapshot_bytes),
                   answer_sha256=digest(answer_bytes), answer_bytes=len(answer_bytes), answer_format="assistant_accessibility_tree",
                   original_request_file="GPTPRO_REQUEST.md", completion_snapshot="GPTPRO_COMPLETION.aria.txt",
                   completion_binding=answer.completion_binding, recovery_model_sends=0)
    save("GPTPRO_RECEIPT.json", (json.dumps(receipt, indent=2, ensure_ascii=False) + "\n").encode())
    print(len(answer_bytes), digest(answer_bytes), digest(snapshot_bytes))


if __name__ == "__main__":
    main()
