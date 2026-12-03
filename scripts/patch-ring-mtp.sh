#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# vLLM PR 70956, commit 4996d70800dd9a876628f988c7a67801633a2843.
# https://github.com/vllm-project/vllm/pull/70956
# Adapt the import context to 0.34.0. Forward accepted-token counts to the
# Bailing linear-attention builder so rejected tokens do not advance its state.
set -euo pipefail

site=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')
cd "$site"
if grep -Fq 'if not attn_metadata_builder.supports_spec_decode_metadata:' vllm/v1/worker/gpu/model_states/mamba_hybrid.py; then
  exit 0
fi
patch --batch --forward --fuzz=0 -p1 <<'PATCH'
--- a/vllm/v1/attention/backend.py
+++ b/vllm/v1/attention/backend.py
@@ -619,6 +619,8 @@ class AttentionMetadataBuilder(ABC, Generic[M]):
     # eager build() is needed between steps or between the batches that replay
     # it, whether the graph holds one draft forward or a multi-step loop.
     supports_draft_decode_metadata_update: bool = False
+    # Whether build() takes num_accepted_tokens and num_decode_draft_tokens_cpu.
+    supports_spec_decode_metadata: ClassVar[bool] = False

     @abstractmethod
     def __init__(
--- a/vllm/v1/attention/backends/gdn_attn.py
+++ b/vllm/v1/attention/backends/gdn_attn.py
@@ -204,6 +204,7 @@ class GDNAttentionMetadata:
 class GDNAttentionMetadataBuilder(AttentionMetadataBuilder[GDNAttentionMetadata]):
     kv_cache_spec: MambaSpec
     _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
+    supports_spec_decode_metadata = True

     @classmethod
     def get_varlen_cudagraph_max_query_len(
--- a/vllm/v1/attention/backends/linear_attn.py
+++ b/vllm/v1/attention/backends/linear_attn.py
@@ -221,10 +221,14 @@ def build(  # type: ignore[override]
             state_indices_tensor = state_indices_tensor.unsqueeze(-1)

         decode_threshold = self.reorder_batch_threshold if use_spec_decode else 1
+        # Only the prefill path clears a new request's state, so prompts and
+        # prefill chunks of at most 1 + k tokens must not run as spec decodes.
         num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
             split_decodes_and_prefills(
                 common_attn_metadata,
                 decode_threshold=decode_threshold,
+                treat_short_extends_as_decodes=not use_spec_decode
+                or common_attn_metadata.is_prefilling is None,
             )
         )
         state_indices_tensor_d, state_indices_tensor_p = torch.split(
--- a/vllm/v1/attention/backends/mamba_attn.py
+++ b/vllm/v1/attention/backends/mamba_attn.py
@@ -96,6 +96,7 @@ class BaseMambaAttentionMetadataBuilder(AttentionMetadataBuilder[M], abc.ABC):
     metadata_cls: type[M]
     reorder_batch_threshold: int = 1
     _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
+    supports_spec_decode_metadata: ClassVar[bool] = True

     # Will be disabled if speculative decoding is used
     supports_update_block_table: bool = True
--- a/vllm/v1/worker/gpu/model_states/mamba_hybrid.py
+++ b/vllm/v1/worker/gpu/model_states/mamba_hybrid.py
@@ -12,15 +12,10 @@
 from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType
 from vllm.triton_utils import tl, triton
 from vllm.utils.torch_utils import async_tensor_h2d
-from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
 from vllm.v1.attention.backends.mamba2_attn import (
     Mamba2AttentionMetadata,
     Mamba2AttentionMetadataBuilder,
 )
-from vllm.v1.attention.backends.short_conv_attn import (
-    PleShortConvAttentionMetadataBuilder,
-    ShortConvAttentionMetadataBuilder,
-)
 from vllm.v1.core.sched.output import NewRequestData
 from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
 from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
@@ -54,15 +49,7 @@ def get_extra_common_attn_kwargs(
     def get_extra_attn_kwargs(
         self, attn_metadata_builder: Any, num_reqs: int
     ) -> dict[str, Any]:
-        if not isinstance(
-            attn_metadata_builder,
-            (
-                Mamba2AttentionMetadataBuilder,
-                GDNAttentionMetadataBuilder,
-                ShortConvAttentionMetadataBuilder,
-                PleShortConvAttentionMetadataBuilder,
-            ),
-        ):
+        if not attn_metadata_builder.supports_spec_decode_metadata:
             return {}
         return {
             "num_accepted_tokens": None
PATCH
