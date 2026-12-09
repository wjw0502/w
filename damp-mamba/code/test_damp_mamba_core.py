"""Small CPU smoke tests that do not download a backbone or dataset."""

import torch
import torch.nn.functional as F

from damp_mamba_model import (
    DAMPPrototypeClassifier,
    MultiScaleDAMPHead,
    prototype_consistency_loss,
    prototype_separation_loss,
    raw_protonet_scores,
)


def test_multiscale_shapes_and_gradients():
    torch.manual_seed(7)
    batch = 8
    head = MultiScaleDAMPHead(
        stage_channels=(16, 32, 64), global_dim=64,
        embed_dim=24, adapter_dim=8, dropout=0.0,
    )
    pooled = torch.randn(batch, 64)
    features = [
        torch.randn(batch, 8, 56, 56),
        torch.randn(batch, 16, 28, 28),
        torch.randn(batch, 32, 14, 14),
        torch.randn(batch, 64, 7, 7),
    ]
    global_feature, tokens = head(pooled, features)
    assert global_feature.shape == (batch, 24)
    assert tokens.shape == (batch, 196, 24)
    assert torch.allclose(global_feature.norm(dim=-1), torch.ones(batch), atol=1e-5)
    assert torch.allclose(tokens.norm(dim=-1), torch.ones(batch, 196), atol=1e-5)
    (global_feature.sum() + tokens.sum()).backward()
    assert any(parameter.grad is not None for parameter in head.parameters())


def test_competitive_prototypes_and_scores():
    torch.manual_seed(11)
    ways, shot, queries, tokens, dim = 5, 3, 4, 49, 32
    classifier = DAMPPrototypeClassifier(
        foreground_fraction=0.25, query_fraction=0.20
    )
    support_global = F.normalize(torch.randn(ways, shot, dim), dim=-1)
    support_tokens = F.normalize(torch.randn(ways, shot, tokens, dim), dim=-1)
    query_global = F.normalize(torch.randn(ways * queries, dim), dim=-1)
    query_tokens = F.normalize(torch.randn(ways * queries, tokens, dim), dim=-1)
    first = classifier.build_prototypes(support_global, support_tokens)
    second = classifier.build_prototypes(
        F.normalize(support_global + 0.01 * torch.randn_like(support_global), dim=-1),
        F.normalize(support_tokens + 0.01 * torch.randn_like(support_tokens), dim=-1),
    )
    scores, details = classifier.score_queries(query_global, query_tokens, first)
    assert scores.shape == (ways * queries, ways)
    assert first.discriminative_scores.shape == (ways, shot, tokens)
    assert first.foreground_weights.shape == (ways, shot, tokens)
    assert torch.allclose(
        first.foreground_weights.sum(dim=-1),
        torch.ones(ways, shot),
        atol=1e-5,
    )
    loss = (
        F.cross_entropy(scores, torch.arange(ways).repeat_interleave(queries))
        + prototype_consistency_loss(first, second)
        + prototype_separation_loss(first.prototypes)
    )
    loss.backward()
    assert classifier.logit_scale.grad is not None
    assert details["local_scores"].shape == scores.shape


def test_raw_protonet():
    torch.manual_seed(17)
    support = torch.randn(5, 2, 20)
    query = torch.randn(15, 20)
    assert raw_protonet_scores(support, query).shape == (15, 5)


if __name__ == "__main__":
    test_multiscale_shapes_and_gradients()
    test_competitive_prototypes_and_scores()
    test_raw_protonet()
    print("DAMP-Mamba core smoke tests passed")
