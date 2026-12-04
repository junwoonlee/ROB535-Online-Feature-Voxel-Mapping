from __future__ import annotations

import time

import torch


class StreamingKMeansCompressor:
    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device(device)
        self._stream_centers = None
        self._stream_weights = None

    @torch.no_grad()
    def compress(
        self,
        dictionary: torch.Tensor,
        batch_features: torch.Tensor,
        size: int = 2048,
        micro_factor: int = 5,
        batch_size: int = 65536,
        max_iter_local: int = 10,
        max_iter_global: int = 20,
        tol: float = 1e-4,
        verbose: bool = False,
    ) -> torch.Tensor:
        if batch_features.numel() == 0:
            return dictionary

        if dictionary.numel() > 0:
            target_device = dictionary.device
            target_dtype = dictionary.dtype
        else:
            target_device = batch_features.device
            target_dtype = batch_features.dtype

        device = self.device
        x_batch = batch_features.to(device=device, dtype=torch.float32)
        batch_count, feature_dim = x_batch.shape

        def _kmeans_unweighted(x: torch.Tensor, num_centers: int) -> tuple[torch.Tensor, torch.Tensor]:
            num_points = x.shape[0]
            if num_points <= num_centers:
                return x.clone(), torch.ones(num_points, device=device, dtype=torch.float32)

            centers = x[torch.randperm(num_points, device=device)[:num_centers]].clone()
            for iteration in range(max_iter_local):
                previous = centers.clone()
                labels = torch.empty(num_points, device=device, dtype=torch.long)
                for start in range(0, num_points, batch_size):
                    end = min(start + batch_size, num_points)
                    distances = torch.cdist(x[start:end], centers)
                    labels[start:end] = distances.argmin(dim=1)

                sums = torch.zeros_like(centers)
                counts = torch.zeros(num_centers, device=device, dtype=torch.float32)
                sums.index_add_(0, labels, x)
                counts.index_add_(0, labels, torch.ones(num_points, device=device))

                non_empty = counts > 0
                centers[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(1)
                empty = ~non_empty
                if bool(empty.any()):
                    centers[empty] = x[torch.randperm(num_points, device=device)[: int(empty.sum().item())]]
                shift = torch.norm(centers - previous, dim=1).mean()
                if verbose:
                    print(f"[stream-local] iter={iteration} shift={shift.item():.6e}")
                if shift < tol:
                    break

            counts = torch.zeros(num_centers, device=device, dtype=torch.float32)
            for start in range(0, num_points, batch_size):
                end = min(start + batch_size, num_points)
                distances = torch.cdist(x[start:end], centers)
                labels = distances.argmin(dim=1)
                counts.index_add_(0, labels, torch.ones(end - start, device=device))
            return centers, counts

        def _weighted_kmeans(y: torch.Tensor, weights: torch.Tensor, num_centers: int) -> tuple[torch.Tensor, torch.Tensor]:
            num_points = y.shape[0]
            probs = weights / weights.sum()
            init_idx = torch.multinomial(probs, num_centers, replacement=num_points < num_centers)
            centers = y[init_idx].clone()

            for iteration in range(max_iter_global):
                previous = centers.clone()
                sum_weights = torch.zeros(num_centers, device=device, dtype=torch.float32)
                sum_points = torch.zeros(num_centers, feature_dim, device=device, dtype=torch.float32)
                for start in range(0, num_points, batch_size):
                    end = min(start + batch_size, num_points)
                    distances = torch.cdist(y[start:end], centers)
                    labels = distances.argmin(dim=1)
                    weight_chunk = weights[start:end]
                    sum_weights.index_add_(0, labels, weight_chunk)
                    sum_points.index_add_(0, labels, weight_chunk.unsqueeze(1) * y[start:end])

                non_empty = sum_weights > 0
                centers[non_empty] = sum_points[non_empty] / sum_weights[non_empty].unsqueeze(1)
                empty = ~non_empty
                if bool(empty.any()):
                    centers[empty] = y[torch.multinomial(probs, int(empty.sum().item()), replacement=True)]
                shift = torch.norm(centers - previous, dim=1).mean()
                if verbose:
                    print(f"[stream-global] iter={iteration} shift={shift.item():.6e}")
                if shift < tol:
                    break

            cluster_weights = torch.zeros(num_centers, device=device, dtype=torch.float32)
            for start in range(0, num_points, batch_size):
                end = min(start + batch_size, num_points)
                distances = torch.cdist(y[start:end], centers)
                labels = distances.argmin(dim=1)
                cluster_weights.index_add_(0, labels, weights[start:end])
            return centers, cluster_weights

        micro_centers = min(micro_factor * size, batch_count)
        if verbose:
            start_time = time.time()
            print(f"[stream] compress batch={batch_count} micro={micro_centers}")
        batch_centers, batch_weights = _kmeans_unweighted(x_batch, micro_centers)

        if self._stream_centers is not None and self._stream_weights is not None and self._stream_centers.numel() > 0:
            previous_centers = self._stream_centers.to(device=device, dtype=torch.float32)
            previous_weights = self._stream_weights.to(device=device, dtype=torch.float32)
            y = torch.cat([previous_centers, batch_centers], dim=0)
            weights = torch.cat([previous_weights, batch_weights], dim=0)
        else:
            y = batch_centers
            weights = batch_weights

        if y.shape[0] <= size:
            global_centers = y
            global_weights = weights
        else:
            global_centers, global_weights = _weighted_kmeans(y, weights, size)

        self._stream_centers = global_centers.detach()
        self._stream_weights = global_weights.detach()

        if verbose:
            print(f"[stream] finished in {time.time() - start_time:.3f}s")
        return global_centers.to(device=target_device, dtype=target_dtype)
