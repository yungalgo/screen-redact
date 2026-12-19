import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from train.model import Ettin2DForPII, SpatialEmbeddings2D, recall_weighted_focal_bce


def test_spatial_embeddings_zero_init_and_nonzero_step1_grad():
    spatial = SpatialEmbeddings2D(hidden_size=32, coord_dim=8)
    bboxes = torch.tensor([[[10, 20, 300, 40, 290, 20], [0, 0, 1000, 1000, 1000, 1000]]], dtype=torch.long)

    out = spatial(bboxes)
    assert out.shape == (1, 2, 32)
    # Exact zero output at initialization!
    assert torch.allclose(out, torch.zeros_like(out), atol=0.0)

    # Non-zero gradient flows into projection weights immediately on step 1
    loss = (out * torch.randn_like(out)).sum()
    loss.backward()
    assert spatial.proj.weight.grad is not None
    assert spatial.proj.weight.grad.abs().sum().item() > 0.0


def test_ettin2d_forward_and_recall_weighted_loss():
    cfg = transformers.BertConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
    )
    model = Ettin2DForPII.from_config(cfg, coord_dim=8)
    ids = torch.randint(0, 256, (2, 16))
    mask = torch.ones((2, 16), dtype=torch.long)
    bboxes = torch.randint(0, 1001, (2, 16, 6))
    labels = torch.full((2, 16), 0, dtype=torch.long)
    labels[:, 0] = -100
    labels[:, 5:8] = 1

    logits = model(ids, mask, bboxes)
    assert logits.shape == (2, 16)

    loss = recall_weighted_focal_bce(logits, labels, pos_weight=8.0, gamma=1.5)
    loss.backward()
    assert loss.item() > 0.0

    # Verify FN penalty strictly exceeds FP penalty at equal confidence error
    fn_loss = recall_weighted_focal_bce(torch.tensor([-2.0]), torch.tensor([1]), pos_weight=8.0)
    fp_loss = recall_weighted_focal_bce(torch.tensor([2.0]), torch.tensor([0]), pos_weight=8.0)
    assert fn_loss.item() > fp_loss.item() * 7.0
