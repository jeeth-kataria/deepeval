import pytest

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams
from deepeval.test_run.cache import Cache, MetricConfiguration


class _StaticJudge(DeepEvalBaseLLM):
    def __init__(self):
        pass

    def load_model(self):
        return self

    def get_model_name(self):
        return "static-judge"

    def generate(self, prompt, schema=None):
        raise AssertionError("the cache comparison must not call the judge")

    async def a_generate(self, prompt, schema=None):
        raise AssertionError("the cache comparison must not call the judge")


LENIENT = [Rubric(score_range=(0, 10), expected_outcome="Any helpful reply.")]
STRICT = [
    Rubric(score_range=(0, 2), expected_outcome="No policy link."),
    Rubric(score_range=(3, 10), expected_outcome="Links the policy."),
]


def _geval(rubric=None):
    return GEval(
        name="Refund handling",
        criteria="Does the reply handle the refund request well?",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        rubric=rubric,
        model=_StaticJudge(),
    )


def _as_read_from_cache_file(configuration: MetricConfiguration):
    return MetricConfiguration.model_validate_json(
        configuration.model_dump_json()
    )


def test_changed_geval_rubric_does_not_reuse_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval(LENIENT))
    )

    assert not Cache.same_metric_configs(_geval(STRICT), cached)
    assert not Cache.same_metric_configs(_geval(), cached)


def test_same_geval_rubric_reuses_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval(STRICT))
    )

    assert Cache.same_metric_configs(_geval(STRICT), cached)


def test_geval_without_rubric_reuses_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval())
    )

    assert Cache.same_metric_configs(_geval(), cached)


def test_rubric_added_after_caching_does_not_reuse_cached_score():
    # Cache files written before the rubric was recorded look the same: the
    # entry has no rubric.
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval())
    )
    assert getattr(cached, "rubric", None) is None

    assert not Cache.same_metric_configs(_geval(STRICT), cached)


def _loop_metric(
    repetition_threshold=3,
    similarity_threshold=0.85,
    check_tool_repetition=True,
    check_reasoning_stagnation=True,
    check_call_graph_cycles=True,
):
    from deepeval.metrics.agent_loop_detection import AgentLoopDetectionMetric

    return AgentLoopDetectionMetric(
        repetition_threshold=repetition_threshold,
        similarity_threshold=similarity_threshold,
        check_tool_repetition=check_tool_repetition,
        check_reasoning_stagnation=check_reasoning_stagnation,
        check_call_graph_cycles=check_call_graph_cycles,
        async_mode=False,
    )


def test_loop_detection_same_config_reuses_cache():
    """Identical AgentLoopDetectionMetric configs should produce a cache hit."""
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_loop_metric())
    )
    assert Cache.same_metric_configs(_loop_metric(), cached)


def test_loop_detection_repetition_threshold_change_invalidates_cache():
    """Changing repetition_threshold must produce a cache miss.

    Regression for: https://github.com/confident-ai/deepeval/issues/4180
    repetition_threshold was not stored in MetricConfiguration, so a threshold
    change silently reused a stale cached score.
    """
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_loop_metric(repetition_threshold=7))
    )
    assert not Cache.same_metric_configs(
        _loop_metric(repetition_threshold=3), cached
    )


def test_loop_detection_similarity_threshold_change_invalidates_cache():
    """Changing similarity_threshold must produce a cache miss."""
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(
            _loop_metric(similarity_threshold=0.9)
        )
    )
    assert not Cache.same_metric_configs(
        _loop_metric(similarity_threshold=0.7), cached
    )


@pytest.mark.parametrize(
    "flag",
    [
        "check_tool_repetition",
        "check_reasoning_stagnation",
        "check_call_graph_cycles",
    ],
)
def test_loop_detection_check_flag_change_invalidates_cache(flag):
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_loop_metric())
    )
    assert not Cache.same_metric_configs(_loop_metric(**{flag: False}), cached)


def test_loop_detection_legacy_cache_misses_with_matching_common_fields():
    metric = _loop_metric(repetition_threshold=7)
    current = Cache.create_metric_configuration(metric)
    assert Cache.same_metric_configs(metric, _as_read_from_cache_file(current))

    # Keep all common settings (including include_reason) identical so the
    # only difference is the missing loop settings in a pre-upgrade file.
    legacy_json = current.model_dump_json(
        exclude={
            "repetition_threshold",
            "similarity_threshold",
            "check_tool_repetition",
            "check_reasoning_stagnation",
            "check_call_graph_cycles",
        }
    )
    legacy = MetricConfiguration.model_validate_json(legacy_json)
    assert not Cache.same_metric_configs(metric, legacy)
