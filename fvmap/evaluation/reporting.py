from __future__ import annotations

from fvmap.evaluation.common import fmt_numeric


def print_final_evaluation(final_evaluation: dict[str, object]) -> None:
    full_map = final_evaluation.get("full_map")
    resources = final_evaluation.get("resources", {})

    if final_evaluation.get("evaluation_mode") == "semantic_fps_only":
        fps = resources.get("fps") if isinstance(resources, dict) else None
        print(
            "[eval] semantic/FPS-only: "
            f"fps={fmt_numeric(fps)} cos_loss=skipped l2_loss=skipped"
        )

        def _print_semantic_only(stage: str, result: object) -> None:
            if not isinstance(result, dict):
                return
            metrics = result.get("metrics", {})
            if not isinstance(metrics, dict):
                return

            def _percent(value: object) -> str:
                return "na" if value is None else f"{float(value) * 100.0:.3f}%"

            print(
                f"[eval_semantic] {stage}: "
                f"miou={_percent(metrics.get('miou'))} "
                f"fmiou={_percent(metrics.get('fmiou'))} "
                f"acc={_percent(metrics.get('accuracy'))} "
                f"f1={_percent(metrics.get('mf1score'))}"
            )

        _print_semantic_only("full", final_evaluation.get("semantic_3d"))
        return

    if isinstance(full_map, dict):
        resource_parts: list[str] = []
        fps = resources.get("fps")
        if fps is not None:
            resource_parts.append(f"fps={fmt_numeric(fps)}")
        cpu_rss = resources.get("cpu_rss_mb")
        if cpu_rss is not None:
            resource_parts.append(f"cpu_rss={fmt_numeric(cpu_rss)}MB")
        gpu_alloc = resources.get("gpu_allocated_mb")
        if gpu_alloc is not None:
            resource_parts.append(f"gpu_alloc={fmt_numeric(gpu_alloc)}MB")
        gpu_reserved = resources.get("gpu_reserved_mb")
        if gpu_reserved is not None:
            resource_parts.append(f"gpu_reserved={fmt_numeric(gpu_reserved)}MB")
        latent_storage = resources.get("latent_map_storage_mb")
        if latent_storage is not None:
            resource_parts.append(f"latent_map={fmt_numeric(latent_storage)}MB")
        resource_text = f" {' '.join(resource_parts)}" if resource_parts else ""
        print(
            "[eval] full: "
            f"l2_loss={fmt_numeric(full_map.get('l2_loss'))} "
            f"cos_loss={fmt_numeric(full_map.get('cos_loss'))}"
            f"{resource_text}"
        )
    map_mean_reference = final_evaluation.get("map_mean_reference")
    if isinstance(map_mean_reference, dict):
        print(
            "[eval] map_mean_reference: "
            f"l2_loss={fmt_numeric(map_mean_reference.get('l2_loss'))} "
            f"cos_loss={fmt_numeric(map_mean_reference.get('cos_loss'))}"
        )

    semantic = final_evaluation.get("semantic_3d")
    if isinstance(semantic, dict):
        metrics = semantic.get("metrics", {})
        if isinstance(metrics, dict):
            def _fmt_percent(value: object) -> str:
                return "na" if value is None else f"{float(value) * 100.0:.3f}%"

            print(
                "[eval_semantic] "
                f"acc={_fmt_percent(metrics.get('accuracy'))} "
                f"miou={_fmt_percent(metrics.get('miou'))} "
                f"fmiou={_fmt_percent(metrics.get('fmiou'))} "
                f"samples={int(metrics.get('samples', 0))} "
                f"path={semantic.get('semantic_eval_path', 'na')}"
            )
