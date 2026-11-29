"""Use the verified Track C bridge readback on this supplemental review packet."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLDER = HERE.parent / "taylor_opus_gptpro_review_20261129"


def main():
    source = OLDER / "capture_reviews.py"
    assert sha256(source.read_bytes()).hexdigest() == "be092e3958ccd67bb38fa26a278244dd9ce0edd9c3650a9dad3421d4318b3ea4"
    spec = spec_from_file_location("track_c_review_readback", source)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HERE = HERE
    assert sha256(mod.CLEAN.read_bytes()).hexdigest() == "5d60e9dc456b122b94fc632575272ba75c4653db192d29f62c0665706f21d0ef"
    if sys.argv[1] == "opus":
        folder = Path(sys.argv[2])
        mod.capture_opus(folder)
        mod.put("OPUS_REQUEST.md", (folder / "prompt.txt").read_bytes())
        return 0
    code = mod.capture_pro()
    if code == 0:
        receipt = json.loads((HERE / "GPTPRO_RECEIPT.json").read_bytes())
        assert receipt["conversation_url"].endswith("6b0c63cf-6448-83ed-9787-717ef646fae1")
        assert receipt["answer_sha256"] != "5b9a216ddf79521d0a342aac185c13e2df6cd145a15ccd9fb8252f10b9da86d9"
    return code


if __name__ == "__main__":
    raise SystemExit(main())
