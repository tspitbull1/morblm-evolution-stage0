"""MorbLM v2.0 Core Infrastructure: 1-Pass Organ Bus, Speculative/Constrained Decoding, and Plugin Registry."""

from morblm.core.llm_bridge import (
    LLMBridgeConfig,
    LocalLLMFusionBridge,
    PREFERRED_UKRAINIAN_MODELS,
)
from morblm.core.plugins import (
    PluginRegistry,
    PluginStatus,
    register_morblm_v2_defaults,
)
from morblm.core.ultrafast_engine import (
    FrameReuseCache,
    PrefixCacheStats,
    PrefixKVCache,
    SharedWeightAsyncObserver,
)

try:
    from morblm.core.decoding import (
        JSONGrammarLogitProcessor,
        LogitProcessor,
        RegexPrefixConstrainedProcessor,
        SpeculativeDecodeResult,
        greedy_decode,
        json_prefix_status,
        prompt_lookup_speculative_decode,
    )
    from morblm.core.organ_bus import (
        DECISION_LABELS,
        BusResult,
        GatedFeatureRouter,
        LatentMessageEncoder,
        OrganSpec,
        SinglePassOrganBus,
        ValidatorGate,
    )
except ImportError:
    pass

__all__ = [
    # organ_bus
    "DECISION_LABELS",
    "OrganSpec",
    "BusResult",
    "LatentMessageEncoder",
    "GatedFeatureRouter",
    "ValidatorGate",
    "SinglePassOrganBus",
    # decoding
    "SpeculativeDecodeResult",
    "LogitProcessor",
    "greedy_decode",
    "prompt_lookup_speculative_decode",
    "json_prefix_status",
    "JSONGrammarLogitProcessor",
    "RegexPrefixConstrainedProcessor",
    # plugins
    "PluginStatus",
    "PluginRegistry",
    "register_morblm_v2_defaults",
    # llm_bridge
    "LLMBridgeConfig",
    "LocalLLMFusionBridge",
    "PREFERRED_UKRAINIAN_MODELS",
    # ultrafast_engine
    "PrefixCacheStats",
    "PrefixKVCache",
    "FrameReuseCache",
    "SharedWeightAsyncObserver",
]
