
import pytest
import torch

from conditional_transfer.strategy import ConditionalICON
from main import Config


def test_strategy_requires_the_sampled_population():
    config = Config(n=4, hidden=5, layers=1, embedding_dim=3)
    strategy = ConditionalICON(config, 2, "cpu")
    with pytest.raises(ValueError, match="freshly sampled population"):
        strategy.updateDistribution(torch.zeros(2, 4), torch.zeros(2))
    population = strategy.sample_solutions(2)
    with pytest.raises(ValueError, match="freshly sampled population"):
        strategy.updateDistribution(population.clone(), torch.ones(2))
    result = strategy.updateDistribution(population, torch.ones(2))
    assert result["generator_updates"] == config.ppo_epochs
    assert "graph_updates" not in result
    with pytest.raises(ValueError, match="freshly sampled population"):
        strategy.updateDistribution(population, torch.ones(2))
