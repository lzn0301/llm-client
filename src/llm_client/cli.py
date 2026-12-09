"""Lightweight zero-dependency CLI for image generation and multi-reference editing."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from llm_client.client import ImageGenerationResult, LLMClient

_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/svg+xml": ".svg",
}

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}


def _parse_optional_str(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in {"none", "null"}:
        return None
    return stripped


def _resolve_prompt(args: argparse.Namespace) -> Optional[str]:
    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        text = prompt_path.read_text(encoding="utf-8").strip()
        if text:
            return text
    if args.prompt_opt:
        return args.prompt_opt
    if args.prompt_pos:
        return args.prompt_pos
    if args.task == "upscale" and args.refs:
        return None
    raise ValueError("A prompt must be provided via positional argument, --prompt/-p, or --prompt-file.")


def _ext_for_mime(mime_type: Optional[str]) -> str:
    if not mime_type:
        return ".png"
    return _MIME_TO_EXT.get(mime_type.lower().split(";")[0].strip(), ".png")


def _build_output_paths(
    *,
    out_arg: str,
    prefix: str,
    total_n: int,
    batch_index: int,
    mime_types: List[str],
    image_count: int,
) -> List[Path]:
    out_path = Path(out_arg)
    is_single_file = total_n == 1 and image_count == 1 and out_path.suffix.lower() in _IMAGE_SUFFIXES
    if is_single_file:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return [out_path]

    out_dir = out_path.parent if out_path.suffix.lower() in _IMAGE_SUFFIXES else out_path
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: List[Path] = []
    for sub_idx in range(image_count):
        mime = mime_types[sub_idx] if sub_idx < len(mime_types) else "image/png"
        ext = _ext_for_mime(mime)
        if image_count == 1:
            filename = f"{prefix}_{batch_index:02d}{ext}"
        else:
            filename = f"{prefix}_{batch_index:02d}_{sub_idx + 1:02d}{ext}"
        paths.append(out_dir / filename)
    return paths


def _save_result_files(
    *,
    result: ImageGenerationResult,
    out_arg: str,
    prefix: str,
    total_n: int,
    batch_index: int,
    save_meta: bool,
) -> List[Tuple[Path, Optional[Path]]]:
    target_paths = _build_output_paths(
        out_arg=out_arg,
        prefix=prefix,
        total_n=total_n,
        batch_index=batch_index,
        mime_types=result.mime_types,
        image_count=len(result.images),
    )
    saved: List[Tuple[Path, Optional[Path]]] = []
    for idx, (img_bytes, img_path) in enumerate(zip(result.images, target_paths)):
        img_path.write_bytes(img_bytes)
        meta_path: Optional[Path] = None
        if save_meta:
            meta_path = img_path.with_suffix(".json")
            mime = result.mime_types[idx] if idx < len(result.mime_types) else "image/png"
            meta_payload: Dict[str, Any] = {
                "file": str(img_path),
                "model": result.model,
                "requested_model": result.requested_model,
                "tier": result.tier,
                "key_tier": result.key_tier,
                "fallback_used": result.fallback_used,
                "duration_s": round(result.duration_s, 3),
                "mime_type": mime,
                "text": result.text,
            }
            meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        saved.append((img_path, meta_path))
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-image",
        description="Generate or edit images via llm-client with multi-reference support, strict model control, and batch sampling.",
    )
    parser.add_argument("prompt_pos", nargs="?", help="Image generation or editing prompt.")
    parser.add_argument("-p", "--prompt", dest="prompt_opt", help="Image generation or editing prompt (overrides positional).")
    parser.add_argument("--prompt-file", help="Read prompt text from a UTF-8 file.")
    parser.add_argument(
        "-r",
        "--refs",
        nargs="+",
        default=None,
        help="One or more reference image paths for image-to-image / multi-reference editing.",
    )
    parser.add_argument("-m", "--model", default=None, help="Concrete model name or tier (e.g. image, image_pro, gemini-nano-banana-3).")
    parser.add_argument("--tier", default="image", help="Logical image tier when --model is omitted (default: image).")
    parser.add_argument("--strict", action="store_true", help="Disable silent model fallback (locks to requested/primary model).")
    parser.add_argument("-a", "--aspect", default=None, help="Aspect ratio (e.g. 1:1, 4:5, 16:9; defaults to 1:1 unless --task upscale; pass 'none' to omit).")
    parser.add_argument("-s", "--size", default="1K", help="Image size (e.g. 512, 1K, 2K, 4K, 8K, or WxH; pass 'none' to omit).")
    parser.add_argument(
        "--background",
        choices=["auto", "transparent", "opaque"],
        default=None,
        help="Background transparency mode via Interactions API v1beta (e.g. transparent for RGBA PNG).",
    )
    parser.add_argument(
        "--task",
        choices=["upscale", "svg_layering"],
        default=None,
        help="Nano Banana 3 specialized task via Interactions API v1beta (upscale or svg_layering).",
    )
    parser.add_argument(
        "--mime-type",
        choices=["image/png", "image/jpeg"],
        default=None,
        help="Explicit output MIME type via Interactions API v1beta.",
    )
    parser.add_argument(
        "--interactions",
        action="store_true",
        help="Force Gemini Interactions API (v1beta) even without --background/--task/--mime-type.",
    )
    parser.add_argument("-n", "--n", type=int, default=1, help="Number of images/runs to generate (default: 1).")
    parser.add_argument("-c", "--concurrency", type=int, default=None, help="Max concurrent requests (default: min(n, 4)).")
    parser.add_argument("-o", "--out", default=".", help="Output file path (for n=1) or directory (default: current dir).")
    parser.add_argument("--prefix", default="image", help="Filename prefix when writing to a directory (default: image).")
    parser.add_argument(
        "--routing-mode",
        choices=["free_first", "paid_first", "free_only", "paid_only"],
        default=None,
        help="Override LLM_ROUTING_MODE for this run.",
    )
    parser.add_argument("--timeout-ms", type=int, default=None, help="Per-request image timeout in milliseconds.")
    parser.add_argument("--save-meta", action="store_true", help="Save a .json sidecar file with model/key/latency metadata next to each image.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.n < 1:
        parser.error("--n must be >= 1")
    concurrency = args.concurrency if args.concurrency is not None else min(args.n, 4)
    if concurrency < 1:
        parser.error("--concurrency must be >= 1")

    try:
        prompt = _resolve_prompt(args)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    if args.aspect is None:
        aspect_ratio = None if args.task == "upscale" else "1:1"
    else:
        aspect_ratio = _parse_optional_str(args.aspect)
    image_size = _parse_optional_str(args.size)

    client_kwargs: Dict[str, Any] = {}
    if args.routing_mode:
        client_kwargs["routing_mode"] = args.routing_mode
    if args.timeout_ms is not None:
        client_kwargs["image_timeout_ms"] = args.timeout_ms

    client = LLMClient(**client_kwargs)

    def _run_one(batch_index: int) -> Tuple[int, Optional[ImageGenerationResult], Optional[Exception]]:
        try:
            call_kwargs: Dict[str, Any] = {
                "reference_images": args.refs,
                "model": args.model,
                "tier": args.tier,
                "strict_model": args.strict,
                "aspect_ratio": aspect_ratio,
                "image_size": image_size,
                "timeout_ms": args.timeout_ms,
                "step_name": f"cli_image_{batch_index:02d}",
            }
            if args.background is not None:
                call_kwargs["background"] = args.background
            if args.task is not None:
                call_kwargs["task"] = args.task
            if args.mime_type is not None:
                call_kwargs["output_mime_type"] = args.mime_type
            if args.interactions:
                call_kwargs["use_interactions"] = True

            res = client.generate_images_with_meta(prompt, **call_kwargs)
            return batch_index, res, None
        except Exception as exc:
            return batch_index, None, exc

    results: List[Tuple[int, Optional[ImageGenerationResult], Optional[Exception]]] = []
    if args.n == 1 or concurrency == 1:
        for i in range(1, args.n + 1):
            results.append(_run_one(i))
    else:
        with ThreadPoolExecutor(max_workers=min(concurrency, args.n)) as pool:
            futures = [pool.submit(_run_one, i) for i in range(1, args.n + 1)]
            for fut in as_completed(futures):
                results.append(fut.result())
        results.sort(key=lambda item: item[0])

    success_count = 0
    failure_count = 0
    for batch_index, res, err in results:
        if err is not None or res is None:
            failure_count += 1
            print(f"[{batch_index}/{args.n}] FAILED: {err}", file=sys.stderr)
            continue

        saved_items = _save_result_files(
            result=res,
            out_arg=args.out,
            prefix=args.prefix,
            total_n=args.n,
            batch_index=batch_index,
            save_meta=args.save_meta,
        )
        success_count += 1
        for img_path, meta_path in saved_items:
            fallback_tag = " [FALLBACK]" if res.fallback_used else ""
            meta_note = f" | meta={meta_path}" if meta_path else ""
            print(
                f"[{batch_index}/{args.n}] saved={img_path} | model={res.model}{fallback_tag} "
                f"| key_tier={res.key_tier} | duration={res.duration_s:.2f}s{meta_note}"
            )

    print(f"Summary: {success_count}/{args.n} succeeded, {failure_count} failed.")
    return 0 if failure_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
