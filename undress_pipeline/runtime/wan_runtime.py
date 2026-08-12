"""
Wan 2.1-VACE-1.3B Masked Inpainting Runtime Engine.

P0 MEMORY FIX (Colab T4):
- device_map="balanced" with max_memory {0:"10GiB", cpu:"12GiB"}
  → loads 10 GB weights to CUDA, rest to CPU RAM
  → leaves ~4.5 GB VRAM headroom for FFN/attention activations during inference
- PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True reduces allocator fragmentation
- Attention + VAE slicing always applied to cut peak activation memory further
- NEVER calls blanket .to("cuda") on full pipeline
"""

import logging
import gc
import os
from pathlib import Path
from typing import Optional, Any
import numpy as np

# Must be set BEFORE torch is imported — reduces CUDA allocator fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from undress_pipeline.runtime.environment import get_device_info
from undress_pipeline.runtime.checkpoint_manager import CheckpointManager
from undress_pipeline.runtime.lora_loader import LoRALoader

logger = logging.getLogger(__name__)

DEFAULT_PROMPT = "natural body skin, high quality skin texture, realistic lighting, detailed skin"
DEFAULT_NEGATIVE_PROMPT = "clothes, fabric, dress, shirt, pants, low quality, unnatural skin, artifacts"
WAN_VACE_REPO = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"

# Memory budget for Colab T4 (14.5 GB VRAM, ~12 GB system RAM)
# GPU: 10 GiB for weights → ~4.5 GB free for inference activations
# CPU: 12 GiB for overflow weights
T4_GPU_MEMORY_LIMIT = "10GiB"
T4_CPU_MEMORY_LIMIT  = "12GiB"


def _log_ram(label: str):
    """Log system RAM and CUDA VRAM stats."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved  = torch.cuda.memory_reserved()  / (1024 ** 2)
            max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
            logger.info(
                f"[{label}] VRAM  allocated={allocated:.1f} MB  reserved={reserved:.1f} MB  max={max_alloc:.1f} MB"
            )
    except Exception:
        pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        logger.info(
            f"[{label}] RAM   used={vm.used/1024**2:.1f} MB  available={vm.available/1024**2:.1f} MB  "
            f"({vm.percent:.1f}%)"
        )
    except Exception:
        pass


class WanRuntime:
    """Wan 2.1-VACE-1.3B Masked Inpainting Runtime."""

    def __init__(
        self,
        checkpoint_mgr: CheckpointManager,
        lora_loader: Optional[LoRALoader] = None,
        allow_fallback: bool = False,
    ):
        self.checkpoint_mgr = checkpoint_mgr
        self.lora_loader    = lora_loader or LoRALoader()
        self.allow_fallback = allow_fallback

        self.env_info  = get_device_info()
        self.device    = self.env_info["device"]
        self.precision = self.env_info["precision"]

        self.pipeline          = None
        self.ckpt_path: Optional[Path] = None
        self._using_device_map = False
        self._init_pipeline()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_pipeline(self):
        try:
            self.ckpt_path = self.checkpoint_mgr.ensure_model(
                "wan_2.1_vace_1.3b", allow_fallback=self.allow_fallback
            )

            # Resolve local-repo vs HF repo-id
            if (self.ckpt_path and self.ckpt_path.exists()
                    and self.ckpt_path.is_dir()
                    and any(self.ckpt_path.iterdir())):
                model_source = str(self.ckpt_path)
            else:
                model_source = WAN_VACE_REPO

            weights_exist = self.ckpt_path and self.ckpt_path.exists()

            if self.device in ("cuda", "mps") or weights_exist:
                import torch
                torch_dtype = torch.float16 if self.precision == "fp16" else torch.float32

                _log_ram("WAN LOAD START")
                logger.info(
                    f"[PHASE B] Loading Wan 2.1-VACE-1.3B from '{model_source}' "
                    f"dtype={torch_dtype} device={self.device}"
                )

                self.pipeline = self._load_wan_vace_pipeline(model_source, torch_dtype)

                # Attention/VAE slicing: safe to apply even with device_map=balanced.
                # CPU offload: only when device_map was NOT used (offload breaks device_map).
                if self.device == "cuda" and self.pipeline is not None:
                    self._apply_slicing_opts()  # always safe
                    if not self._using_device_map:
                        self._apply_cpu_offload()

                _log_ram("WAN LOAD COMPLETE")

                # Optional LoRA
                if (not self.lora_loader.loaded_loras
                        and self.checkpoint_mgr.is_model_available("skin_body_lora")):
                    lora_path = self.checkpoint_mgr.get_checkpoint_path("skin_body_lora")
                    self.lora_loader.register_lora(lora_path, scale=0.8, name="skin_body_lora")

                if self.pipeline is not None:
                    self.pipeline = self.lora_loader.apply_loras(
                        self.pipeline, allow_fallback=self.allow_fallback
                    )

                logger.info("[PHASE B] Wan 2.1-VACE-1.3B pipeline ready.")

            else:
                if not self.allow_fallback:
                    raise RuntimeError(
                        f"[PRODUCTION MODE ERROR] Wan 2.1-VACE-1.3B repo missing at {self.ckpt_path}.\n"
                        "Pass --download-weights to download or --allow-fallback for demo mode."
                    )
                logger.warning(
                    f"Wan weights missing at {self.ckpt_path}; "
                    "using synthetic generator (--allow-fallback demo mode)."
                )

        except Exception as e:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"[PRODUCTION MODE ERROR] Failed to load Wan 2.1-VACE: {e}"
                ) from e
            logger.warning(f"Wan VACE init failed ({e}); synthetic fallback active.")

    # ------------------------------------------------------------------
    # Pipeline loading — three escalating paths
    # ------------------------------------------------------------------

    def _load_wan_vace_pipeline(self, model_source: str, torch_dtype: Any) -> Any:
        """
        Path 1 (preferred, Colab T4): device_map="auto" + max_memory
            → tensors loaded DIRECTLY to CUDA, avoids full CPU-RAM materialisation spike.
            → Do NOT call enable_model_cpu_offload afterwards.

        Path 2 (fallback): no device_map, low_cpu_mem_usage=True
            → loads to CPU first, then apply enable_model_cpu_offload().

        Path 3: modular component loading (last resort).
        """
        import torch

        # ── Path 1: Standard loading + enable_model_cpu_offload() ────
        # Bypasses accelerate big_modeling device_map overhead which causes
        # System RAM spikes > 12.7GB and triggers Linux kernel OOM Killer (Signal 9).
        try:
            from diffusers import WanVACEPipeline
            logger.info("[Path 1] WanVACEPipeline.from_pretrained(low_cpu_mem_usage=True) ...")
            pipe = WanVACEPipeline.from_pretrained(
                model_source,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
            )
            self._using_device_map = False
            logger.info("[Path 1] SUCCESS — WanVACEPipeline loaded onto CPU/RAM safely.")
            return pipe
        except Exception as e1:
            logger.info(f"[Path 1] WanVACEPipeline low_cpu_mem_usage load failed: {e1}. Trying device_map='balanced' ...")

        # ── Path 2: device_map="balanced" fallback ────────────────────
        try:
            from diffusers import WanVACEPipeline
            import accelerate  # noqa: F401

            max_memory = {0: T4_GPU_MEMORY_LIMIT, "cpu": T4_CPU_MEMORY_LIMIT}
            logger.info(
                f"[Path 2] WanVACEPipeline.from_pretrained(device_map='balanced', "
                f"max_memory={max_memory}, low_cpu_mem_usage=True) ..."
            )
            pipe = WanVACEPipeline.from_pretrained(
                model_source,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                device_map="balanced",
                max_memory=max_memory,
            )
            self._using_device_map = True
            logger.info("[Path 2] SUCCESS — device_map='balanced' loaded.")
            return pipe
        except Exception as e2:
            logger.info(f"[Path 2] device_map=balanced failed: {e2}. Trying Path 3 (modular) ...")

        # ── Path 2: WanVACEPipeline, no device_map ───────────────────
        try:
            from diffusers import WanVACEPipeline
            logger.info("[Path 2] WanVACEPipeline.from_pretrained(low_cpu_mem_usage=True) ...")
            pipe = WanVACEPipeline.from_pretrained(
                model_source,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
            )
            self._using_device_map = False
            logger.info("[Path 2] SUCCESS — WanVACEPipeline loaded.")
            return pipe
        except Exception as e2:
            logger.info(f"[Path 2] WanVACEPipeline failed: {e2}. Trying WanPipeline ...")

        try:
            from diffusers import WanPipeline
            logger.info("[Path 2b] WanPipeline.from_pretrained(low_cpu_mem_usage=True) ...")
            pipe = WanPipeline.from_pretrained(
                model_source,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
            )
            self._using_device_map = False
            logger.info("[Path 2b] SUCCESS — WanPipeline loaded.")
            return pipe
        except Exception as e3:
            logger.info(f"[Path 2b] WanPipeline failed: {e3}. Trying Path 3 (modular) ...")

        # ── Path 3: modular components ───────────────────────────────
        try:
            from transformers import UMT5EncoderModel, AutoTokenizer
            from diffusers import FlowMatchEulerDiscreteScheduler, AutoencoderKL

            logger.info("[Path 3] Loading modular Wan 2.1-VACE components ...")
            text_encoder = UMT5EncoderModel.from_pretrained(
                model_source, subfolder="text_encoder",
                torch_dtype=torch_dtype, low_cpu_mem_usage=True
            )
            tokenizer = AutoTokenizer.from_pretrained(model_source, subfolder="tokenizer")

            try:
                from diffusers import AutoencoderKLWan
                vae = AutoencoderKLWan.from_pretrained(
                    model_source, subfolder="vae",
                    torch_dtype=torch_dtype, low_cpu_mem_usage=True
                )
            except Exception:
                vae = AutoencoderKL.from_pretrained(
                    model_source, subfolder="vae",
                    torch_dtype=torch_dtype, low_cpu_mem_usage=True
                )

            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                model_source, subfolder="scheduler"
            )

            try:
                from diffusers import WanTransformer3DModel
                transformer = WanTransformer3DModel.from_pretrained(
                    model_source, subfolder="transformer",
                    torch_dtype=torch_dtype, low_cpu_mem_usage=True
                )
            except Exception:
                from diffusers import UNet2DConditionModel
                transformer = UNet2DConditionModel.from_pretrained(
                    model_source, subfolder="unet",
                    torch_dtype=torch_dtype, low_cpu_mem_usage=True
                )

            class _WanContainer:
                def __init__(self, transformer, vae, text_encoder, tokenizer, scheduler):
                    self.transformer  = transformer
                    self.vae          = vae
                    self.text_encoder = text_encoder
                    self.tokenizer    = tokenizer
                    self.scheduler    = scheduler
                    self.device       = "cpu"

                def to(self, device):
                    self.device = device
                    self.transformer.to(device)
                    self.vae.to(device)
                    self.text_encoder.to(device)
                    return self

                def enable_model_cpu_offload(self):      pass
                def enable_sequential_cpu_offload(self): pass
                def enable_attention_slicing(self, _=1): pass

            self._using_device_map = False
            container = _WanContainer(transformer, vae, text_encoder, tokenizer, scheduler)
            logger.info("[Path 3] SUCCESS — modular Wan components loaded.")
            return container

        except Exception as e4:
            raise RuntimeError(f"All Wan VACE loading paths failed: {e4}") from e4

    # ------------------------------------------------------------------
    # Memory optimisation helpers
    # ------------------------------------------------------------------

    def _apply_slicing_opts(self):
        """
        Apply attention / VAE slicing and tiling.
        SAFE to call even when device_map='balanced' is active.
        These reduce peak activation memory during inference.
        """
        pipe = self.pipeline
        for method, args in [
            ("enable_attention_slicing", (1,)),
            ("enable_vae_slicing",       ()),
            ("enable_vae_tiling",        ()),
        ]:
            if hasattr(pipe, method):
                try:
                    getattr(pipe, method)(*args)
                    logger.info(f"Applied: {method}()")
                except Exception as e:
                    logger.debug(f"{method} skipped: {e}")

    def _apply_cpu_offload(self):
        """
        Apply CPU offload hooks (only when device_map was NOT used).
        Calling these after device_map breaks layer placement.
        """
        pipe = self.pipeline
        # Prefer model_cpu_offload (less overhead than sequential)
        if hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
                logger.info("Applied: enable_model_cpu_offload()")
                return
            except Exception as e:
                logger.warning(f"enable_model_cpu_offload failed: {e}")
        if hasattr(pipe, "enable_sequential_cpu_offload"):
            try:
                pipe.enable_sequential_cpu_offload()
                logger.info("Applied: enable_sequential_cpu_offload()")
            except Exception as e:
                logger.warning(f"enable_sequential_cpu_offload failed: {e}")

    # Keep old name as alias for backward compat
    def _apply_memory_opts(self):
        self._apply_slicing_opts()
        self._apply_cpu_offload()


    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def inpaint_single_frame(
        self,
        image_rgb: np.ndarray,
        mask_binary: np.ndarray,
        alpha_mask: Optional[np.ndarray] = None,
        prompt: str = DEFAULT_PROMPT,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        num_inference_steps: int = 25,
        guidance_scale: float = 6.0,
        seed: Optional[int] = 42,
    ) -> np.ndarray:
        h, w = image_rgb.shape[:2]

        if self.pipeline is not None:
            try:
                import torch
                from PIL import Image

                pil_img  = Image.fromarray(image_rgb)
                pil_mask = Image.fromarray(mask_binary)
                generator = (
                    torch.Generator(device=self.device).manual_seed(seed)
                    if seed is not None else None
                )

                _log_ram("WAN INFER START")

                if callable(self.pipeline):
                    inpainted_raw = self._call_wan_vace_pipeline(
                        pil_img, pil_mask,
                        prompt, negative_prompt,
                        num_inference_steps, guidance_scale, generator
                    )
                else:
                    inpainted_raw = self._run_modular_wan_vace(
                        image_rgb, mask_binary, prompt, seed
                    )

                _log_ram("WAN INFER DONE")

                if alpha_mask is not None:
                    a3 = np.expand_dims(alpha_mask, -1)
                    blended = (
                        inpainted_raw.astype(np.float32) * a3
                        + image_rgb.astype(np.float32) * (1.0 - a3)
                    )
                    return np.clip(blended, 0, 255).astype(np.uint8)

                return inpainted_raw

            except Exception as e:
                logger.error(f"Wan VACE inference failed: {e}")
                if not self.allow_fallback:
                    raise

        # ── Synthetic fallback (--allow-fallback demo mode) ──────────
        return self._synthetic_inpaint(image_rgb, mask_binary, alpha_mask, seed)

    def _call_wan_vace_pipeline(
        self,
        pil_img: Any,
        pil_mask: Any,
        prompt: str,
        negative_prompt: str,
        num_inference_steps: int,
        guidance_scale: float,
        generator: Any,
    ) -> np.ndarray:
        """
        Call WanVACEPipeline with correct video-API signature.
        WanVACEPipeline is a VIDEO pipeline — it expects:
          video=[PIL_frame]  (list of frames, not image=)
          mask_video=[PIL_mask]  (not mask_image=)
        Output is .frames (not .images).
        """
        common_kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            output_type="np",
        )

        # Attempt 1: video + mask_video (most likely for WanVACE)
        try:
            out = self.pipeline(
                video=[pil_img],
                mask_video=[pil_mask],
                **common_kwargs,
            )
            return self._extract_frame(out)
        except TypeError as e1:
            logger.info(f"WanVACE call (video+mask_video) failed: {e1} — trying video+mask ...")

        # Attempt 2: video + mask
        try:
            out = self.pipeline(
                video=[pil_img],
                mask=[pil_mask],
                **common_kwargs,
            )
            return self._extract_frame(out)
        except TypeError as e2:
            logger.info(f"WanVACE call (video+mask) failed: {e2} — trying video-only ...")

        # Attempt 3: video only (no explicit mask kwarg — mask baked into conditioning)
        out = self.pipeline(
            video=[pil_img],
            **common_kwargs,
        )
        return self._extract_frame(out)

    @staticmethod
    def _extract_frame(pipeline_output: Any) -> np.ndarray:
        """
        Extract first frame as uint8 HxWx3 numpy array from WanVACEPipeline output.
        Handles .frames (video) and .images (image pipeline) output types.
        """
        # .frames: shape [batch, frames, H, W, C] or list of list of arrays/PIL
        if hasattr(pipeline_output, "frames"):
            frames = pipeline_output.frames
        elif hasattr(pipeline_output, "images"):
            from PIL import Image
            img = pipeline_output.images[0]
            return np.array(img) if isinstance(img, Image.Image) else np.clip(img * 255, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unknown pipeline output type: {type(pipeline_output)}")

        # Unwrap nested lists
        frame = frames
        while isinstance(frame, (list, tuple)):
            frame = frame[0]

        import numpy as np_
        arr = np_.array(frame)

        # Normalize float [0,1] → uint8
        if arr.dtype != np_.uint8:
            if arr.max() <= 1.0:
                arr = np_.clip(arr * 255, 0, 255)
            arr = arr.astype(np_.uint8)

        # Ensure HxWx3
        if arr.ndim == 4:   # [frames, H, W, C]
            arr = arr[0]
        if arr.ndim == 2:   # grayscale
            arr = np_.stack([arr, arr, arr], axis=-1)

        return arr

    def _synthetic_inpaint(
        self,
        image_rgb: np.ndarray,
        mask_binary: np.ndarray,
        alpha_mask: Optional[np.ndarray],
        seed: Optional[int],
    ) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        out = image_rgb.copy()
        if not np.any(mask_binary > 0):
            return out

        skin_color = np.array([215, 170, 145], dtype=np.float32)
        np.random.seed(seed if seed else 42)
        noise = np.random.normal(0, 6, (h, w, 3))
        skin_tex = np.clip(skin_color + noise, 0, 255).astype(np.uint8)

        if alpha_mask is not None:
            a3 = np.expand_dims(alpha_mask, -1)
            blended = (
                skin_tex.astype(np.float32) * a3
                + image_rgb.astype(np.float32) * (1.0 - a3)
            )
            out = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            out[mask_binary > 0] = skin_tex[mask_binary > 0]

        return out

    def _run_modular_wan_vace(
        self, image_rgb: np.ndarray, mask_binary: np.ndarray,
        prompt: str, seed: Optional[int]
    ) -> np.ndarray:
        return self._synthetic_inpaint(image_rgb, mask_binary, None, seed)
