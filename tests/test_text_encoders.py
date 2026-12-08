"""Text encoder tests (need PyTorch). The real DistilBERT download test runs only when
RUN_DOWNLOAD_TESTS=1 is set; everything else works offline."""

import os
from pathlib import Path

import torch

from src.models.text_encoders import (
    ATTRIBUTE_CLASSES,
    AttributeEncoder,
    AttributeHeads,
    BiLSTMTextEncoder,
    ContrastiveProjection,
    PretrainedTextEncoder,
    build_text_encoder,
)

PROMPTS = ["A slow sad song in A minor.", "Fast happy pop!", "Calm"]


def _attr_targets(b=3):
    t = {k: torch.full((b,), -1, dtype=torch.long) for k in ATTRIBUTE_CLASSES}
    t["tempo"][0], t["mood"][0], t["key"][0], t["mode"][0] = 0, 2, 9, 1
    t["tempo"][1], t["mood"][1] = 2, 0
    return t


def test_bilstm_encoder_shapes_mask_and_grad():
    enc = BiLSTMTextEncoder(d_model=32, n_buckets=128, emb_dim=16)
    out = enc(PROMPTS)
    assert out.pooled.shape == (3, 32) and out.tokens.shape[0] == 3 and out.tokens.shape[2] == 32
    assert out.mask[2].sum() == 1 and out.mask[0].sum() == 7            # "calm" = 1 word
    out.pooled.sum().backward()
    assert enc.embed.weight.grad is not None
    assert enc.word_ids("Hello hello") == enc.word_ids("hello HELLO")    # stable, case-insensitive


def test_attribute_encoder_uses_only_mentioned():
    enc = AttributeEncoder(d_model=16)
    t = _attr_targets()
    out = enc(attr_targets=t)
    assert out.tokens.shape == (3, len(ATTRIBUTE_CLASSES), 16) and out.mask.all()
    t2 = {k: v.clone() for k, v in t.items()}
    t2["density"][2] = 1                                                 # sample 2 changes...
    out2 = enc(attr_targets=t2)
    assert torch.allclose(out.pooled[:2], out2.pooled[:2])               # ...others unaffected
    assert not torch.allclose(out.pooled[2], out2.pooled[2])


def test_cfg_null_selection():
    enc = BiLSTMTextEncoder(d_model=8, n_buckets=64, emb_dim=8)
    out = enc(PROMPTS)
    keep = torch.tensor([True, False, True])
    mixed = out.select(keep, enc.null(3))
    assert torch.equal(mixed.pooled[0], out.pooled[0])
    assert torch.equal(mixed.pooled[1], enc.null_pooled[0])
    assert mixed.mask[1].sum() == 1 and torch.equal(mixed.tokens[1, 0], enc.null_token[0, 0])
    assert torch.equal(mixed.mask[2], out.mask[2])


def test_heads_and_projection():
    heads = AttributeHeads(16)
    logits = heads(torch.randn(4, 16))
    assert {k: v.shape[-1] for k, v in logits.items()} == ATTRIBUTE_CLASSES
    z = ContrastiveProjection(16, 8)(torch.randn(4, 16))
    assert torch.allclose(z.norm(dim=-1), torch.ones(4), atol=1e-5)


def _tiny_hf_model(tmp_path: Path) -> str:
    """Save a tiny randomly initialised DistilBERT + WordPiece tokenizer (no download needed)."""
    from transformers import DistilBertConfig, DistilBertModel

    try:
        from transformers import BertTokenizerFast as Tok
    except ImportError:  # transformers versions without the *Fast alias
        from transformers import BertTokenizer as Tok
    tmp_path.mkdir(parents=True, exist_ok=True)
    words = "a slow sad song in minor fast happy pop calm ! .".split()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    Tok(vocab_file=str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    cfg = DistilBertConfig(vocab_size=len(vocab), dim=32, n_layers=3, n_heads=2, hidden_dim=64,
                           max_position_embeddings=64)
    DistilBertModel(cfg).save_pretrained(tmp_path)
    return str(tmp_path)


def test_pretrained_encoder_offline_tiny_model(tmp_path: Path):
    enc = PretrainedTextEncoder(d_model=16, model_name=_tiny_hf_model(tmp_path), unfreeze_last_n=1)
    layers = enc._layers()
    assert all(p.requires_grad for p in layers[-1].parameters())
    assert not any(p.requires_grad for layer in layers[:-1] for p in layer.parameters())
    assert not any(p.requires_grad for p in enc.backbone.embeddings.parameters())
    out = enc(PROMPTS)
    assert out.pooled.shape == (3, 16) and out.tokens.shape[2] == 16
    out.pooled.sum().backward()
    assert layers[-1].parameters().__next__().grad is not None

    frozen = PretrainedTextEncoder(d_model=16, model_name=str(tmp_path), unfreeze_last_n=0)
    frozen.train()
    assert not frozen.backbone.training and frozen.proj.training   # frozen backbone stays in eval mode


def test_build_text_encoder_factory():
    assert isinstance(build_text_encoder({"type": "bilstm", "n_buckets": 64}, 16), BiLSTMTextEncoder)
    assert isinstance(build_text_encoder({"type": "attributes"}, 16), AttributeEncoder)


def test_real_distilbert_download():
    if os.environ.get("RUN_DOWNLOAD_TESTS") != "1":
        print("  (set RUN_DOWNLOAD_TESTS=1 to test the real distilbert-base-uncased download)")
        return
    enc = PretrainedTextEncoder(d_model=64, unfreeze_last_n=2)
    out = enc(PROMPTS)
    assert out.pooled.shape == (3, 64)
    n_train = sum(p.numel() for p in enc.backbone.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in enc.backbone.parameters())
    assert 0 < n_train < n_all
