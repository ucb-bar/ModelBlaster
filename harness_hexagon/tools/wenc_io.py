"""Whisper tiny.en encoder on the NPU: inputs and fp32 references for `htp run`, and the comparison of the board outputs.
  python wenc_io.py make OUT_DIR [N]          -> in_<k>.bin (log-mel [1, 80, 2 T] f32), ref_<k>.bin (fp32 [1, T, 384])
  python wenc_io.py cmp OUT_DIR BOARD_DIR     -> max |diff|, relative L2, cosine per sample (board out_<k>.bin)
  python wenc_io.py text OUT_DIR BOARD_DIR T  -> greedy transcripts (transformers decoder) from the fp32 and the NPU encoder
Environment as models/whisper_tiny_enc.py (MB_WENC_T, MB_WENC_CLIPS, HF_HOME)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
cmd, out = sys.argv[1], sys.argv[2]
if cmd == "make":
    import torch
    from models import whisper_tiny_enc as W
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    m = W.get_model(); os.makedirs(out, exist_ok=True)
    with torch.no_grad():
        for k, x in enumerate(W.mel_inputs(n, offset=5)):
            x.numpy().astype(np.float32).tofile(f"{out}/in_{k}.bin"); m(x).numpy().astype(np.float32).tofile(f"{out}/ref_{k}.bin")
    print("wrote", n, "samples, T =", W.T_ENC)
elif cmd == "cmp":
    bd = sys.argv[3]; r = {}
    for k in range(64):
        if not os.path.exists(f"{out}/ref_{k}.bin") or not os.path.exists(f"{bd}/out_{k}.bin"): continue
        a = np.fromfile(f"{bd}/out_{k}.bin", np.float32); b = np.fromfile(f"{out}/ref_{k}.bin", np.float32)
        r[k] = dict(max_abs=float(np.abs(a - b).max()), ref_absmax=float(np.abs(b).max()), rel_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
                    cos=float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    print(json.dumps(r, indent=1))


def decode(enc_out_file, T):
    """greedy transcript (transformers WhisperForConditionalGeneration, tiny.en decoder) from an encoder output [1, T, 384]"""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperTokenizer
    if "_m" not in globals():
        globals()["_m"] = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny.en").eval()
        globals()["_t"] = WhisperTokenizer.from_pretrained("openai/whisper-tiny.en")
    h = torch.from_numpy(np.fromfile(enc_out_file, np.float32).reshape(1, T, 384))
    from transformers.modeling_outputs import BaseModelOutput
    with torch.no_grad():
        ids = _m.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h), max_new_tokens=40)
    return _t.batch_decode(ids, skip_special_tokens=True)[0]


if cmd == "text":
    bd, T = sys.argv[3], int(sys.argv[4])
    for k in range(64):
        if os.path.exists(f"{out}/ref_{k}.bin") and os.path.exists(f"{bd}/out_{k}.bin"):
            print(k, "fp32:", repr(decode(f"{out}/ref_{k}.bin", T)), "npu:", repr(decode(f"{bd}/out_{k}.bin", T)))
