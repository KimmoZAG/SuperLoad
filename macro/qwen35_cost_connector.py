"""Local-only ablation for the standalone wheel. Never expose this endpoint."""

from superload.integrations.hybrid_vllm import SuperLoadHybridConnector


class CostTrialConnector(SuperLoadHybridConnector):
    def _reload_estimate(self, request, length):
        # Only a private benchmark service enables these two controls.
        params = request.kv_transfer_params or {}
        arm = params.get("cost_trial", "cost")
        if arm == "all":
            return None
        if arm == "size":
            return self.budget.costs.estimate(length, 0)
        return super()._reload_estimate(request, length)
