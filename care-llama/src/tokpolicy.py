"""Every tokenization decision in one place: BOS, pad, EOS, left-truncation. Qwen has no BOS token, so the
Qwen path is identical to the pre-refactor behaviour (tests/test_tokpolicy.py proves it)."""
from common import USE_BOS, PAD_TOKEN

def bos_ids(tok):
    return [tok.bos_token_id] if (USE_BOS and tok.bos_token_id is not None) else []

def encode_prompt(tok, text):
    return bos_ids(tok) + tok(text, add_special_tokens=False).input_ids

def encode_prompts(tok, texts):
    b = bos_ids(tok)
    return [b + ids for ids in tok(list(texts), add_special_tokens=False).input_ids]

def encode_choice(tok, text):
    return tok(text, add_special_tokens=False).input_ids          # answers/choices never get BOS

def get_eos_id(tok):
    assert tok.eos_token_id is not None, "tokenizer has no EOS"
    return tok.eos_token_id

def get_pad_id(tok):
    if PAD_TOKEN:
        pid = tok.convert_tokens_to_ids(PAD_TOKEN)
        assert pid is not None and pid >= 0 and pid != tok.unk_token_id, f"pad token {PAD_TOKEN!r} not in vocab"
        return pid
    assert tok.pad_token_id is not None, "tokenizer has no pad token: set CARE_PAD_TOKEN"
    return tok.pad_token_id

def fit_prompt(p, budget, n_bos=0):
    """Left-truncate to `budget` tokens, keeping the first n_bos (BOS) tokens. Returns (prompt, was_truncated)."""
    if len(p) <= budget:
        return p, False
    keep = budget - n_bos
    assert keep > 0, f"budget {budget} leaves no room after {n_bos} BOS token(s)"
    return p[:n_bos] + p[len(p) - keep:], True
