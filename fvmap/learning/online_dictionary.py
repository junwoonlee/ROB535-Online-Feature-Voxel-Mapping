from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fvmap.learning.decoder_objectives import (
    compressed_prior_reconstruction_loss,
    feature_reconstruction_loss,
    projection_orthogonality_loss,
    residual_dictionary_decode,
)
from fvmap.learning.numerical_diagnostics import analyze_decoder_numerics
from fvmap.learning.streaming_kmeans import StreamingKMeansCompressor


class OnlineDictionaryLearner(nn.Module):
    def __init__(
        self,
        latent_dim: int = 16,
        dictionary_size: int = 2048,
        learning_rate: float = 1e-2,
        dictionary_init_std: float = 1e-3,
        temperature: float = 0.1,
        decoder_sparse_topk: int = 16,
        decoder_sparse_training: bool = False,
        voxel_balanced_feature_loss: bool = False,
        robust_angular_feature_loss: bool = False,
        angular_huber_beta: float = 0.1,
        compressed_prior_robust_loss: bool = False,
        compressed_prior_temporal_weight: float = 0.25,
        compressed_prior_min_observations: int = 2,
        compressed_prior_consistency_floor: float = 0.5,
        compressed_prior_consistency_power: float = 2.0,
        compressed_prior_consistency_min_weight: float = 0.25,
        decoder_residual_weight: float = 0.0,
        decoder_residual_trainable: bool = False,
        projection_orthogonality_weight: float = 0.0,
        freeze_decoder: bool = False,
        decoder_dense_backend: str = "torch",
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.dictionary_size = int(dictionary_size)
        self.learning_rate = float(learning_rate)
        self.dictionary_init_std = float(dictionary_init_std)
        self.temperature = float(temperature)
        self.decoder_sparse_topk = max(0, int(decoder_sparse_topk))
        self.decoder_sparse_training = bool(decoder_sparse_training)
        self.voxel_balanced_feature_loss = bool(voxel_balanced_feature_loss)
        self.robust_angular_feature_loss = bool(robust_angular_feature_loss)
        self.angular_huber_beta = float(angular_huber_beta)
        if self.angular_huber_beta <= 0.0:
            raise ValueError("angular_huber_beta must be positive")
        self.compressed_prior_robust_loss = bool(compressed_prior_robust_loss)
        self.compressed_prior_temporal_weight = max(0.0, float(compressed_prior_temporal_weight))
        self.compressed_prior_min_observations = max(0, int(compressed_prior_min_observations))
        self.compressed_prior_consistency_floor = float(compressed_prior_consistency_floor)
        self.compressed_prior_consistency_power = max(0.0, float(compressed_prior_consistency_power))
        self.compressed_prior_consistency_min_weight = min(
            max(float(compressed_prior_consistency_min_weight), 0.0), 1.0
        )
        resolved_residual = min(max(float(decoder_residual_weight), 0.0), 1.0)
        self.decoder_residual_weight = resolved_residual
        self.decoder_residual_trainable = bool(decoder_residual_trainable and resolved_residual > 0.0)
        self.projection_orthogonality_weight = max(0.0, float(projection_orthogonality_weight))
        self.freeze_decoder = bool(freeze_decoder)
        self.decoder_dense_backend = str(decoder_dense_backend).strip().lower()
        if self.decoder_dense_backend not in {"torch", "triton", "auto"}:
            raise ValueError(
                "decoder_dense_backend must be one of: torch, triton, auto"
            )
        self.device_name = device
        self.device_ref = torch.device(device)

        self.feature_dim: int | None = None
        self.projection: nn.Linear | None = None
        self.dictionary_learnable: nn.Embedding | None = None
        self.latents: nn.Embedding | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.stream_dictionary = torch.empty(0, device=self.device_ref)
        self.compressor = StreamingKMeansCompressor(device=device)
        self.bootstrap_encoder: torch.Tensor | None = None
        self.decoder_residual_logit: nn.Parameter | None = None
        if self.decoder_residual_trainable:
            clipped = min(max(resolved_residual, 1e-4), 1.0 - 1e-4)
            initial_logit = torch.logit(torch.tensor(clipped, dtype=torch.float32))
            self.decoder_residual_logit = nn.Parameter(initial_logit.to(self.device_ref))

    def _apply_decoder_freeze_state(self) -> None:
        trainable = not self.freeze_decoder
        for module in (self.projection, self.dictionary_learnable):
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad_(trainable)
        if self.decoder_residual_logit is not None:
            self.decoder_residual_logit.requires_grad_(trainable)

    def _reset_stream_dictionary_state(self) -> None:
        self.compressor._stream_centers = None
        self.compressor._stream_weights = None

    def _set_stream_dictionary(
        self,
        stream_dictionary: torch.Tensor | None,
        *,
        feature_dim: int,
        fallback_dictionary: torch.Tensor | None = None,
    ) -> None:
        source = stream_dictionary
        if source is None or source.numel() == 0:
            source = fallback_dictionary
        if source is None or source.numel() == 0:
            self.stream_dictionary = torch.empty((0, feature_dim), device=self.device_ref, dtype=torch.float32)
            self._reset_stream_dictionary_state()
            return

        source = torch.as_tensor(source, dtype=torch.float32, device=self.device_ref)
        if source.ndim != 2 or int(source.shape[1]) != int(feature_dim):
            raise ValueError(
                f"Stream dictionary shape {tuple(source.shape)} is incompatible with feature_dim={feature_dim}"
            )

        self.stream_dictionary = source.detach().clone()
        self.compressor._stream_centers = self.stream_dictionary.detach().to(
            device=self.compressor.device,
            dtype=torch.float32,
        )
        self.compressor._stream_weights = torch.ones(
            (self.stream_dictionary.shape[0],),
            device=self.compressor.device,
            dtype=torch.float32,
        )

    def _ensure_initialized(self, feature_dim: int) -> None:
        if self.feature_dim is not None:
            if self.feature_dim != feature_dim:
                raise ValueError(f"Feature dimension changed from {self.feature_dim} to {feature_dim}")
            return

        self.feature_dim = int(feature_dim)
        self.projection = nn.Linear(self.latent_dim, self.feature_dim, bias=False).to(self.device_ref)
        self.dictionary_learnable = nn.Embedding(self.dictionary_size, self.feature_dim).to(self.device_ref)
        nn.init.normal_(self.dictionary_learnable.weight, mean=0.0, std=self.dictionary_init_std)
        self.stream_dictionary = torch.empty((0, self.feature_dim), device=self.device_ref)
        self._reset_stream_dictionary_state()
        self.bootstrap_encoder = torch.randn(self.feature_dim, self.latent_dim, device=self.device_ref, dtype=torch.float32)
        self.bootstrap_encoder = F.normalize(self.bootstrap_encoder, dim=0)
        self._apply_decoder_freeze_state()
        self._rebuild_optimizer()

    def ensure_num_voxels(self, num_voxels: int) -> bool:
        if self.latents is not None and self.latents.num_embeddings >= num_voxels:
            return False

        new_embeddings = nn.Embedding(num_voxels, self.latent_dim).to(self.device_ref)
        nn.init.normal_(new_embeddings.weight, mean=0.0, std=0.05)
        if self.latents is not None:
            with torch.no_grad():
                new_embeddings.weight[: self.latents.num_embeddings].copy_(self.latents.weight)
        self.latents = new_embeddings
        self._rebuild_optimizer()
        return True

    def _rebuild_optimizer(self) -> None:
        params = []
        if self.projection is not None:
            params.extend([param for param in self.projection.parameters() if param.requires_grad])
        if self.dictionary_learnable is not None:
            params.extend([param for param in self.dictionary_learnable.parameters() if param.requires_grad])
        if self.latents is not None:
            params.extend(list(self.latents.parameters()))
        if self.decoder_residual_logit is not None and self.decoder_residual_logit.requires_grad:
            params.append(self.decoder_residual_logit)
        self.optimizer = torch.optim.Adam(params, lr=self.learning_rate) if params else None

    @torch.no_grad()
    def bootstrap_new_voxels(self, voxel_indices: torch.Tensor, gt_features: torch.Tensor) -> None:
        if voxel_indices.numel() == 0:
            return
        if self.latents is None or self.bootstrap_encoder is None:
            raise RuntimeError("Learner must be initialized before bootstrapping voxels")
        latent_seed = gt_features.to(self.device_ref, dtype=torch.float32) @ self.bootstrap_encoder
        latent_seed = F.normalize(latent_seed, dim=-1)
        self.latents.weight[voxel_indices.long()] = latent_seed

    def update_stream_dictionary(self, gt_features: torch.Tensor) -> None:
        if self.feature_dim is None:
            self._ensure_initialized(gt_features.shape[-1])
        self.stream_dictionary = self.compressor.compress(
            self.stream_dictionary,
            gt_features.detach(),
            size=self.dictionary_size,
            verbose=False,
        )
        if self.freeze_decoder:
            return
        if self.dictionary_learnable is None:
            raise RuntimeError("Dictionary module was not initialized")
        with torch.no_grad():
            rows = min(self.dictionary_size, self.stream_dictionary.shape[0])
            self.dictionary_learnable.weight[:rows].copy_(self.stream_dictionary[:rows])
            if rows < self.dictionary_size:
                self.dictionary_learnable.weight[rows:].zero_()

    def decode_latents(
        self,
        latent_batch: torch.Tensor,
        *,
        sparse_topk_override: int | None = None,
    ) -> torch.Tensor:
        if self.projection is None or self.dictionary_learnable is None:
            raise RuntimeError("Learner has not been initialized")
        projected = self.projection(latent_batch)
        residual_fraction: torch.Tensor | float = self.decoder_residual_weight
        if self.decoder_residual_logit is not None:
            residual_fraction = torch.sigmoid(self.decoder_residual_logit)
        return residual_dictionary_decode(
            projected,
            self.dictionary_learnable.weight,
            temperature=self.temperature,
            topk=(
                self.decoder_sparse_topk
                if sparse_topk_override is None
                else max(0, int(sparse_topk_override))
            ),
            residual_fraction=residual_fraction,
            dense_backend=self.decoder_dense_backend,
        )

    def decode_voxel_indices(
        self,
        voxel_indices: torch.Tensor,
        *,
        sparse_topk_override: int | None = None,
    ) -> torch.Tensor:
        if self.latents is None:
            raise RuntimeError("Latent table has not been created")
        return self.decode_latents(
            self.latents(voxel_indices.long()),
            sparse_topk_override=sparse_topk_override,
        )

    def optimize_observations(
        self,
        voxel_indices: torch.Tensor,
        gt_features: torch.Tensor,
        new_voxel_indices: torch.Tensor | None = None,
        new_features: torch.Tensor | None = None,
        replay_voxel_indices: torch.Tensor | None = None,
        replay_features: torch.Tensor | None = None,
        observation_weights: torch.Tensor | None = None,
        observation_prior_counts: torch.Tensor | None = None,
        replay_observation_weights: torch.Tensor | None = None,
        replay_prior_counts: torch.Tensor | None = None,
        map_voxel_coords=None,
        steps: int = 1,
        update_dictionary: bool = True,
    ) -> dict[str, float]:
        del map_voxel_coords
        gt_features = gt_features.to(self.device_ref, dtype=torch.float32)
        self._ensure_initialized(gt_features.shape[-1])
        max_voxel_id = int(voxel_indices.max().item()) if voxel_indices.numel() > 0 else -1
        if replay_voxel_indices is not None and replay_voxel_indices.numel() > 0:
            max_voxel_id = max(max_voxel_id, int(replay_voxel_indices.max().item()))
        self.ensure_num_voxels(max_voxel_id + 1 if max_voxel_id >= 0 else 0)
        if new_voxel_indices is not None and new_features is not None and new_voxel_indices.numel() > 0:
            self.bootstrap_new_voxels(
                new_voxel_indices.long().to(self.device_ref),
                new_features.to(self.device_ref, dtype=torch.float32),
            )

        voxel_indices = voxel_indices.long().to(self.device_ref)
        train_features = gt_features
        train_weights = (
            torch.ones((voxel_indices.numel(),), device=self.device_ref)
            if observation_weights is None
            else observation_weights.to(self.device_ref, dtype=torch.float32)
        )
        train_prior_counts = (
            torch.zeros((voxel_indices.numel(),), device=self.device_ref, dtype=torch.long)
            if observation_prior_counts is None
            else observation_prior_counts.to(self.device_ref, dtype=torch.long)
        )
        replay_count = 0
        if replay_voxel_indices is not None and replay_features is not None and replay_voxel_indices.numel() > 0:
            replay_voxel_indices = replay_voxel_indices.long().to(self.device_ref)
            replay_features = replay_features.to(self.device_ref, dtype=torch.float32)
            voxel_indices = torch.cat([voxel_indices, replay_voxel_indices], dim=0)
            train_features = torch.cat([train_features, replay_features], dim=0)
            replay_weights = (
                torch.ones((replay_voxel_indices.numel(),), device=self.device_ref)
                if replay_observation_weights is None
                else replay_observation_weights.to(self.device_ref, dtype=torch.float32)
            )
            replay_counts = (
                torch.zeros((replay_voxel_indices.numel(),), device=self.device_ref, dtype=torch.long)
                if replay_prior_counts is None
                else replay_prior_counts.to(self.device_ref, dtype=torch.long)
            )
            train_weights = torch.cat([train_weights, replay_weights], dim=0)
            train_prior_counts = torch.cat([train_prior_counts, replay_counts], dim=0)
            replay_count = int(replay_voxel_indices.numel())

        compressed_prior = None
        if self.compressed_prior_robust_loss:
            with torch.no_grad():
                compressed_prior = self.decode_voxel_indices(
                    voxel_indices,
                    sparse_topk_override=(None if self.decoder_sparse_training else 0),
                ).detach()

        if bool(update_dictionary):
            self.update_stream_dictionary(train_features)

        if self.optimizer is None or self.latents is None or self.dictionary_learnable is None:
            raise RuntimeError("Learner is not ready for optimization")

        dictionary_snapshot = self.dictionary_learnable.weight.detach().clone()
        stats = {
            "loss": 0.0,
            "feature_loss": 0.0,
            "dictionary_reg": 0.0,
            "projection_orthogonality_loss": 0.0,
            "projection_orthogonality_weighted_loss": 0.0,
            "compressed_prior_raw_loss": 0.0,
            "compressed_prior_temporal_loss": 0.0,
            "compressed_prior_mean_reliability": 0.0,
            "compressed_prior_mean_raw_weight": 0.0,
            "compressed_prior_fraction": 0.0,
            "compressed_prior_mean_agreement": 0.0,
        }
        steps = max(1, int(steps))

        for _ in range(steps):
            decoded = self.decode_voxel_indices(
                voxel_indices,
                sparse_topk_override=(None if self.decoder_sparse_training else 0),
            )
            prior_stats: dict[str, torch.Tensor] | None = None
            if compressed_prior is not None:
                feature_loss, prior_stats = compressed_prior_reconstruction_loss(
                    decoded,
                    train_features,
                    compressed_prior,
                    observation_weights=train_weights,
                    prior_observation_counts=train_prior_counts,
                    consistency_floor=self.compressed_prior_consistency_floor,
                    consistency_power=self.compressed_prior_consistency_power,
                    consistency_min_weight=self.compressed_prior_consistency_min_weight,
                    min_prior_observations=self.compressed_prior_min_observations,
                    temporal_weight=self.compressed_prior_temporal_weight,
                )
            else:
                feature_loss = feature_reconstruction_loss(
                    decoded,
                    train_features,
                    voxel_indices=voxel_indices,
                    voxel_balanced=self.voxel_balanced_feature_loss,
                    robust_angular=self.robust_angular_feature_loss,
                    angular_huber_beta=self.angular_huber_beta,
                )
            rows = min(dictionary_snapshot.shape[0], self.dictionary_learnable.weight.shape[0])
            dictionary_reg = 0.1 * F.mse_loss(self.dictionary_learnable.weight[:rows], dictionary_snapshot[:rows])
            orthogonality_loss = decoded.new_zeros(())
            orthogonality_weighted_loss = decoded.new_zeros(())
            if self.projection_orthogonality_weight > 0.0:
                orthogonality_loss = projection_orthogonality_loss(self.projection.weight)
                orthogonality_weighted_loss = (
                    orthogonality_loss * self.projection_orthogonality_weight
                )
            loss = (
                feature_loss
                + dictionary_reg
                + orthogonality_weighted_loss
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

            stats["loss"] += float(loss.detach().item())
            stats["feature_loss"] += float(feature_loss.detach().item())
            stats["dictionary_reg"] += float(dictionary_reg.detach().item())
            stats["projection_orthogonality_loss"] += float(orthogonality_loss.detach().item())
            stats["projection_orthogonality_weighted_loss"] += float(
                orthogonality_weighted_loss.detach().item()
            )
            if prior_stats is not None:
                stats["compressed_prior_raw_loss"] += float(prior_stats["raw_loss"].detach().item())
                stats["compressed_prior_temporal_loss"] += float(
                    prior_stats["temporal_loss"].detach().item()
                )
                stats["compressed_prior_mean_reliability"] += float(
                    prior_stats["mean_reliability"].detach().item()
                )
                stats["compressed_prior_mean_raw_weight"] += float(
                    prior_stats["mean_raw_weight"].detach().item()
                )
                stats["compressed_prior_fraction"] += float(
                    prior_stats["prior_fraction"].detach().item()
                )
                stats["compressed_prior_mean_agreement"] += float(
                    prior_stats["mean_prior_agreement"].detach().item()
                )

        for key in stats:
            stats[key] /= float(steps)
        stats["batch_size"] = float(voxel_indices.numel())
        stats["replay_size"] = float(replay_count)
        return stats

    @torch.no_grad()
    def decode_all(self, map_voxel_coords=None, batch_size: int | None = None) -> torch.Tensor:
        del map_voxel_coords
        if self.latents is None:
            return torch.zeros((0, self.feature_dim or 0), device=self.device_ref)
        total = int(self.latents.num_embeddings)
        if total == 0:
            return torch.zeros((0, self.feature_dim or 0), device=self.device_ref)
        if batch_size is None or int(batch_size) <= 0 or total <= int(batch_size):
            indices = torch.arange(total, device=self.device_ref)
            return self.decode_voxel_indices(indices)

        chunk_size = max(1, int(batch_size))
        outputs: list[torch.Tensor] = []
        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)
            indices = torch.arange(start, end, device=self.device_ref)
            outputs.append(self.decode_voxel_indices(indices))
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def numerical_diagnostics(
        self,
        voxel_indices: torch.Tensor,
        gt_features: torch.Tensor,
        replay_voxel_indices: torch.Tensor | None = None,
        replay_features: torch.Tensor | None = None,
        *,
        max_samples: int = 2048,
        assignment_topk: int = 8,
    ) -> dict[str, float | int | None]:
        if self.latents is None or self.projection is None or self.dictionary_learnable is None:
            return {"diagnostic_samples": 0}

        voxel_indices = voxel_indices.long().to(self.device_ref)
        train_features = gt_features.to(self.device_ref, dtype=torch.float32)
        if replay_voxel_indices is not None and replay_features is not None and replay_voxel_indices.numel() > 0:
            replay_voxel_indices = replay_voxel_indices.long().to(self.device_ref)
            replay_features = replay_features.to(self.device_ref, dtype=torch.float32)
            voxel_indices = torch.cat([voxel_indices, replay_voxel_indices], dim=0)
            train_features = torch.cat([train_features, replay_features], dim=0)

        latent_batch = self.latents(voxel_indices)
        return analyze_decoder_numerics(
            latent_batch=latent_batch,
            gt_features=train_features,
            projection_weight=self.projection.weight,
            dictionary_weight=self.dictionary_learnable.weight,
            temperature=self.temperature,
            max_samples=max_samples,
            assignment_topk=assignment_topk,
        )

    def export_decoder_state(
        self,
        detach: bool = True,
        include_stream_dictionary: bool = True,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "decoder_state_version": 2,
            "storage_model": "voxel",
            "latent_dim": int(self.latent_dim),
            "dictionary_size": int(self.dictionary_size),
            "temperature": float(self.temperature),
            "feature_dim": None if self.feature_dim is None else int(self.feature_dim),
            "projection_weight": None,
            "dictionary_weight": None,
            "stream_dictionary": None,
            "decoder_sparse_topk": int(self.decoder_sparse_topk),
            "decoder_sparse_training": bool(self.decoder_sparse_training),
            "decoder_dense_backend": self.decoder_dense_backend,
            "decoder_residual_weight": float(self.decoder_residual_weight),
            "decoder_residual_trainable": bool(self.decoder_residual_trainable),
            "decoder_residual_logit": None,
        }
        if self.projection is not None:
            payload["projection_weight"] = (
                self.projection.weight.detach().clone() if detach else self.projection.weight
            )
        if self.dictionary_learnable is not None:
            payload["dictionary_weight"] = (
                self.dictionary_learnable.weight.detach().clone()
                if detach
                else self.dictionary_learnable.weight
            )
        if include_stream_dictionary:
            payload["stream_dictionary"] = (
                self.stream_dictionary.detach().clone() if detach else self.stream_dictionary
            )
        if self.decoder_residual_logit is not None:
            payload["decoder_residual_logit"] = (
                self.decoder_residual_logit.detach().clone()
                if detach
                else self.decoder_residual_logit
            )
        return payload

    def load_decoder_state(self, payload: dict[str, object], strict: bool = True) -> None:
        payload_storage_model = str(payload.get("storage_model", "voxel"))
        payload_latent_dim = int(payload["latent_dim"])
        payload_dictionary_size = int(payload["dictionary_size"])
        payload_temperature = float(payload["temperature"])
        payload_feature_dim = payload.get("feature_dim")
        payload_sparse_topk = payload.get("decoder_sparse_topk")
        payload_residual_logit = payload.get("decoder_residual_logit")

        if payload_storage_model != "voxel":
            raise ValueError(f"Decoder storage_model {payload_storage_model} does not match learner storage_model voxel")
        if payload_latent_dim != int(self.latent_dim):
            raise ValueError(
                f"Decoder latent_dim {payload_latent_dim} does not match learner latent_dim {self.latent_dim}"
            )
        if payload_dictionary_size != int(self.dictionary_size):
            raise ValueError(
                "Decoder dictionary_size "
                f"{payload_dictionary_size} does not match learner dictionary_size {self.dictionary_size}"
            )
        if strict and payload_temperature != float(self.temperature):
            raise ValueError(
                f"Decoder temperature {payload_temperature} does not match learner temperature {self.temperature}"
            )
        self.temperature = payload_temperature
        if strict and payload_sparse_topk is not None and int(payload_sparse_topk) != self.decoder_sparse_topk:
            raise ValueError(
                f"Decoder sparse top-k {payload_sparse_topk} does not match {self.decoder_sparse_topk}"
            )

        if payload_feature_dim is None:
            self.feature_dim = None
            self.projection = None
            self.dictionary_learnable = None
            self.stream_dictionary = torch.empty((0,), device=self.device_ref)
            self.optimizer = None
            self._reset_stream_dictionary_state()
            return

        self._ensure_initialized(int(payload_feature_dim))
        if self.projection is None or self.dictionary_learnable is None:
            raise RuntimeError("Learner failed to initialize decoder modules")

        projection_weight = payload.get("projection_weight")
        dictionary_weight = payload.get("dictionary_weight")
        if projection_weight is None or dictionary_weight is None:
            raise ValueError("Decoder payload is missing projection or dictionary weights")

        projection_weight = torch.as_tensor(projection_weight, dtype=torch.float32, device=self.device_ref)
        dictionary_weight = torch.as_tensor(dictionary_weight, dtype=torch.float32, device=self.device_ref)
        if tuple(projection_weight.shape) != tuple(self.projection.weight.shape):
            raise ValueError(
                "Projection weight shape "
                f"{tuple(projection_weight.shape)} does not match {tuple(self.projection.weight.shape)}"
            )
        if tuple(dictionary_weight.shape) != tuple(self.dictionary_learnable.weight.shape):
            raise ValueError(
                "Dictionary weight shape "
                f"{tuple(dictionary_weight.shape)} does not match {tuple(self.dictionary_learnable.weight.shape)}"
            )

        with torch.no_grad():
            self.projection.weight.copy_(projection_weight)
            self.dictionary_learnable.weight.copy_(dictionary_weight)
            if payload_residual_logit is not None:
                if self.decoder_residual_logit is None:
                    if strict:
                        raise ValueError("Decoder payload has a trainable residual but learner does not")
                else:
                    self.decoder_residual_logit.copy_(
                        torch.as_tensor(payload_residual_logit, device=self.device_ref, dtype=torch.float32)
                    )

        self._set_stream_dictionary(
            payload.get("stream_dictionary"),
            feature_dim=int(payload_feature_dim),
            fallback_dictionary=dictionary_weight,
        )
        self._apply_decoder_freeze_state()
        self._rebuild_optimizer()

    def save_decoder_state_pt(
        self,
        path: str | Path,
        detach: bool = True,
        include_stream_dictionary: bool = True,
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_decoder_state(
            detach=detach,
            include_stream_dictionary=include_stream_dictionary,
        )
        for key in ("projection_weight", "dictionary_weight", "stream_dictionary"):
            value = payload.get(key)
            if torch.is_tensor(value):
                payload[key] = value.detach().cpu()
        torch.save(payload, path)
        return path

    def load_decoder_state_pt(self, path: str | Path, strict: bool = True) -> None:
        payload = torch.load(Path(path), map_location=self.device_ref, weights_only=False)
        self.load_decoder_state(payload, strict=strict)

    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.state_dict(),
                "feature_dim": self.feature_dim,
                "latent_dim": self.latent_dim,
                "dictionary_size": self.dictionary_size,
                "temperature": self.temperature,
                "storage_model": "voxel",
            },
            path,
        )
        return path

    def storage_stats(self, num_voxels: int | None = None) -> dict[str, object]:
        bytes_per_float = 4
        voxel_count = int(num_voxels if num_voxels is not None else (0 if self.latents is None else self.latents.num_embeddings))
        latent_param_bytes = int(0 if self.latents is None else self.latents.weight.numel() * self.latents.weight.element_size())
        baseline_voxel_latent_bytes = int(voxel_count * self.latent_dim * bytes_per_float)
        projection_bytes = int(0 if self.projection is None else self.projection.weight.numel() * self.projection.weight.element_size())
        dictionary_bytes = int(
            0 if self.dictionary_learnable is None else self.dictionary_learnable.weight.numel() * self.dictionary_learnable.weight.element_size()
        )
        stream_dictionary_bytes = int(self.stream_dictionary.numel() * self.stream_dictionary.element_size())
        bootstrap_bytes = int(0 if self.bootstrap_encoder is None else self.bootstrap_encoder.numel() * self.bootstrap_encoder.element_size())
        common_storage_bytes = projection_bytes + dictionary_bytes + stream_dictionary_bytes + bootstrap_bytes
        latent_train_state_est_bytes = int(latent_param_bytes * 4)
        total_train_state_est_bytes = int((latent_param_bytes + projection_bytes + dictionary_bytes) * 4 + stream_dictionary_bytes + bootstrap_bytes)

        return {
            "storage_model": "voxel",
            "num_voxels": voxel_count,
            "latent_dim": self.latent_dim,
            "latent_parameter_bytes": latent_param_bytes,
            "baseline_voxel_latent_bytes": baseline_voxel_latent_bytes,
            "baseline_voxel_latent_train_state_est_bytes": int(baseline_voxel_latent_bytes * 4),
            "latent_savings_vs_voxel_bytes": int(baseline_voxel_latent_bytes - latent_param_bytes),
            "latent_train_state_est_bytes": latent_train_state_est_bytes,
            "common_storage_bytes": int(common_storage_bytes),
            "projection_bytes": projection_bytes,
            "dictionary_bytes": dictionary_bytes,
            "stream_dictionary_bytes": stream_dictionary_bytes,
            "bootstrap_encoder_bytes": bootstrap_bytes,
            "total_train_state_est_bytes": total_train_state_est_bytes,
            "resolution_levels": [],
        }
