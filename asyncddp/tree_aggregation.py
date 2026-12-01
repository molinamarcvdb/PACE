"""Binary tree aggregation for DP-FTRL.

Ports the tree aggregation algorithm from Google's tensorflow-privacy to
pure PyTorch. Based on Dwork et al. (2010) "Differential Privacy under
Continual Observation" and the efficient variant from Honaker (2015)
"Efficient Use of Differentially Private Binary Trees".

The tree maintains a buffer of O(log T) noise values. Each call to
`get_cumsum_and_update` returns the cumulative noise for the current
leaf (round) and advances the tree state to the next leaf.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class TreeState:
    """State of the binary tree aggregation.

    Attributes:
        level_buffer: List of noise tensors, one per active tree level.
        level_buffer_idx: Tree level index for each entry in level_buffer.
            Level 0 = leaf, level d = node at depth d from leaves.
        step: Current leaf index (0-based).
    """

    level_buffer: list[torch.Tensor] = field(default_factory=list)
    level_buffer_idx: list[int] = field(default_factory=list)
    step: int = 0


class TreeAggregator:
    """Tree aggregator for cumulative noise in DP-FTRL.

    Implements the baseline tree aggregation from Dwork et al. (2010).
    The cumulative noise for step t is the sum of all left-child nodes
    on the path from root to leaf t in the conceptual binary tree.

    The buffer stores at most ceil(log2(T)) entries.
    """

    def __init__(
        self,
        noise_std: float,
        shape: tuple[int, ...],
        seed: int | None = None,
    ) -> None:
        self.noise_std = noise_std
        self.shape = shape
        self._generator = torch.Generator()
        if seed is not None:
            self._generator.manual_seed(seed)
        else:
            self._generator.seed()

    def _generate_noise(self) -> torch.Tensor:
        """Sample Gaussian noise N(0, noise_std²) with the configured shape."""
        return torch.normal(
            mean=0.0,
            std=self.noise_std,
            size=self.shape,
            generator=self._generator,
        )

    def init_state(self) -> TreeState:
        """Initialize tree state for the first leaf node."""
        noise = self._generate_noise()
        return TreeState(
            level_buffer=[noise],
            level_buffer_idx=[0],
            step=0,
        )

    def get_cumsum_and_update(
        self, state: TreeState
    ) -> tuple[torch.Tensor, TreeState]:
        """Return cumulative noise for current step, advance to next.

        Args:
            state: Current tree state.

        Returns:
            (cumsum_noise, new_state) where cumsum_noise is the tree-aggregated
            noise for the prefix sum at the current step.
        """
        # 1. Compute cumulative noise = sum of all entries in the buffer
        cumsum = torch.zeros(self.shape)
        for buf in state.level_buffer:
            cumsum = cumsum + buf

        # 2. Update buffer for the NEXT leaf node
        level_buffer = state.level_buffer
        level_buffer_idx = state.level_buffer_idx

        new_buffer: list[torch.Tensor] = []
        new_idx: list[int] = []

        # Find the lowest level that transitions from right child to left child.
        # While level_buffer_idx[i] == i, those are consecutive left children
        # that will be replaced by a single parent node.
        level = 0
        while level < len(level_buffer_idx) and level_buffer_idx[level] == level:
            level += 1

        # Generate noise for the new node at this level
        new_noise = self._generate_noise()
        new_buffer.append(new_noise)
        new_idx.append(level)

        # Keep remaining buffer entries (higher levels) unchanged
        buf_idx = level
        while buf_idx < len(level_buffer_idx):
            new_buffer.append(level_buffer[buf_idx])
            new_idx.append(level_buffer_idx[buf_idx])
            buf_idx += 1

        new_state = TreeState(
            level_buffer=new_buffer,
            level_buffer_idx=new_idx,
            step=state.step + 1,
        )
        return cumsum, new_state


class EfficientTreeAggregator:
    """Efficient tree aggregator based on Honaker (2015).

    Reduces variance compared to the baseline by recursively averaging
    left and right children with parent noise. The noise std at depth d
    is effectively sigma * sqrt(2^{d-1} / (2^d - 1)), which approaches
    sigma / sqrt(2) for deep trees.
    """

    def __init__(
        self,
        noise_std: float,
        shape: tuple[int, ...],
        seed: int | None = None,
    ) -> None:
        self.noise_std = noise_std
        self.shape = shape
        self._generator = torch.Generator()
        if seed is not None:
            self._generator.manual_seed(seed)
        else:
            self._generator.seed()

    def _generate_noise(self) -> torch.Tensor:
        return torch.normal(
            mean=0.0,
            std=self.noise_std,
            size=self.shape,
            generator=self._generator,
        )

    def init_state(self) -> TreeState:
        noise = self._generate_noise()
        return TreeState(
            level_buffer=[noise],
            level_buffer_idx=[0],
            step=0,
        )

    def _get_cumsum(self, state: TreeState) -> torch.Tensor:
        """Weighted cumulative sum following Honaker (2015).

        Each buffer entry at depth d is weighted by 1 / (2 - 2^{-d}).
        """
        cumsum = torch.zeros(self.shape)
        for buf, d in zip(state.level_buffer, state.level_buffer_idx):
            weight = 1.0 / (2.0 - 2.0 ** (-d))
            cumsum = cumsum + weight * buf
        return cumsum

    def get_cumsum_and_update(
        self, state: TreeState
    ) -> tuple[torch.Tensor, TreeState]:
        """Return weighted cumulative noise, advance to next step."""
        cumsum = self._get_cumsum(state)

        level_buffer = state.level_buffer
        level_buffer_idx = state.level_buffer_idx

        new_buffer: list[torch.Tensor] = []
        new_idx: list[int] = []

        # Start with a new leaf noise
        level = 0
        new_value = self._generate_noise()

        # Recursively merge when the current node is a right child
        while level < len(level_buffer_idx) and level_buffer_idx[level] == level:
            parent_noise = self._generate_noise()
            # Average left and right children, add parent noise
            new_value = 0.5 * (level_buffer[level] + new_value) + parent_noise
            level += 1

        # Store the merged node at the new level
        new_buffer.append(new_value)
        new_idx.append(level)

        # Keep remaining higher-level entries
        buf_idx = level
        while buf_idx < len(level_buffer_idx):
            new_buffer.append(level_buffer[buf_idx])
            new_idx.append(level_buffer_idx[buf_idx])
            buf_idx += 1

        new_state = TreeState(
            level_buffer=new_buffer,
            level_buffer_idx=new_idx,
            step=state.step + 1,
        )
        return cumsum, new_state
