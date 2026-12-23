"""Keep Strata's layer-wise readiness checks on the MLA decode path."""

from vllm_ascend.worker.worker import NPUWorker


class StrataNZWorker(NPUWorker):
    def init_device(self):
        super().init_device()
        from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAImpl
        from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector

        class StrataNZAttention(AscendMLAImpl):
            def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, need_gather_q_kv=False, output=None):
                # A restored 128-token prefix leaves a one-token query, classified as decode.
                # The upstream MLA code waits for the connector only in prefill.
                if attn_metadata is not None and attn_metadata.num_decodes and not attn_metadata.num_prefills:
                    wait_for_kv_layer_from_connector(layer_name)
                return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, need_gather_q_kv, output)

        AscendMLABackend.get_impl_cls = staticmethod(lambda: StrataNZAttention)
