from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from fvmap.learning.online_dictionary import OnlineDictionaryLearner


class OnlineDictionaryLearnerTest(unittest.TestCase):
    def test_decoder_roundtrip_preserves_decoding(self) -> None:
        learner = OnlineDictionaryLearner(
            latent_dim=4,
            dictionary_size=8,
            device="cpu",
        )

        voxel_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        gt_features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        learner.optimize_observations(
            voxel_indices=voxel_indices,
            gt_features=gt_features,
            steps=2,
        )

        latent_batch = learner.latents.weight.detach().clone()
        decoded_before = learner.decode_latents(latent_batch).detach().clone()

        payload = learner.export_decoder_state(detach=True)
        reloaded = OnlineDictionaryLearner(
            latent_dim=4,
            dictionary_size=8,
            device="cpu",
        )
        reloaded.load_decoder_state(payload, strict=True)
        decoded_after = reloaded.decode_latents(latent_batch).detach()
        self.assertTrue(torch.allclose(decoded_before, decoded_after, atol=1e-6))

        with tempfile.TemporaryDirectory() as tmpdir:
            decoder_path = Path(tmpdir) / "decoder.pt"
            learner.save_decoder_state_pt(decoder_path)

            loaded_from_disk = OnlineDictionaryLearner(
                latent_dim=4,
                dictionary_size=8,
                device="cpu",
            )
            loaded_from_disk.load_decoder_state_pt(decoder_path, strict=True)
            decoded_from_disk = loaded_from_disk.decode_latents(latent_batch).detach()
            self.assertTrue(torch.allclose(decoded_before, decoded_from_disk, atol=1e-6))

    def test_freeze_decoder_keeps_pretrained_weights_fixed_while_latents_train(self) -> None:
        pretrained = OnlineDictionaryLearner(
            latent_dim=4,
            dictionary_size=8,
            device="cpu",
        )
        voxel_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        gt_features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        pretrained.optimize_observations(
            voxel_indices=voxel_indices,
            gt_features=gt_features,
            steps=2,
        )
        payload = pretrained.export_decoder_state(detach=True)

        learner = OnlineDictionaryLearner(
            latent_dim=4,
            dictionary_size=8,
            freeze_decoder=True,
            device="cpu",
        )
        learner.load_decoder_state(payload, strict=True)
        learner.ensure_num_voxels(4)
        learner.bootstrap_new_voxels(voxel_indices, gt_features)

        projection_before = learner.projection.weight.detach().clone()
        dictionary_before = learner.dictionary_learnable.weight.detach().clone()
        latents_before = learner.latents.weight.detach().clone()

        learner.optimize_observations(
            voxel_indices=voxel_indices,
            gt_features=gt_features,
            steps=2,
        )

        self.assertTrue(torch.allclose(projection_before, learner.projection.weight.detach(), atol=1e-6))
        self.assertTrue(torch.allclose(dictionary_before, learner.dictionary_learnable.weight.detach(), atol=1e-6))
        self.assertFalse(torch.allclose(latents_before, learner.latents.weight.detach(), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
