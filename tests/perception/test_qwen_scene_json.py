"""Offline tests for decoding Qwen answers and retrying invalid scene JSON."""

import json
from contextlib import contextmanager

import pytest
from PIL import Image

from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer, QwenSceneResponseError
from tricky_doors.perception.refinement import RefinementConfig
from tricky_doors.perception.scene_analysis import SceneJSONError, parse_analysis
from tricky_doors.perception.two_stage import TwoStagePerceiver

VALID = '{"scene_description":"A room with a {pattern}.","view_type":"room"}'
TRUNCATED = '{"scene_description":"A room","view_type":"room",'
MALFORMED = '{"scene_description":"A room",view_type:"room"}'


@pytest.mark.parametrize("response", [
    VALID,
    f"Here is the scene.\n{VALID}\nEnd of analysis.",
    f"Example {{placeholder}} follows.\n```json\n{VALID}\n```\nEnd of analysis.",
    f"~~~\n{VALID}\n~~~",
])
def test_parse_scene_json(response):
    scene = parse_analysis(response)
    assert scene.scene_description == "A room with a {pattern}."
    assert scene.view_type == "room"


@pytest.mark.parametrize(("response", "kind"), [
    (TRUNCATED, "truncated_json"),
    ('```json\n{"scene_description":"A room", "foreground_region": nu', "truncated_json"),
    ('{"scene_description":"A room', "truncated_json"),
    (MALFORMED, "malformed_json"),
    ('{"broken":, "nested":' + VALID + "}", "malformed_json"),
    ('{"scene_description":"A room","view_type":"room","view_type":"puzzle"}', "malformed_json"),
    ('{"scene_description":"A room","view_type":"room","foreground_region":NaN}', "malformed_json"),
    (r'{"scene_description":"\ud800","view_type":"room"}', "malformed_json"),
    (f"[{VALID}]", "invalid_schema"),
    ('{"view_type":"room"}', "invalid_schema"),
    (VALID + "\n" + VALID, "invalid_envelope"),
    (VALID + ",", "invalid_envelope"),
    ("There is a room here.", "missing_json"),
])
def test_invalid_scene_json_is_reported(response, kind):
    with pytest.raises(SceneJSONError) as err:
        parse_analysis(response)
    assert err.value.kind == kind


@pytest.fixture
def mock_analyzer(monkeypatch):
    def make(*responses):
        analyzer = QwenSceneAnalyzer("cuda")
        answers = iter(responses)
        calls = []
        sessions = []

        @contextmanager
        def generation_session(image):
            sessions.append(image)

            def generate(prompt, limit):
                calls.append((prompt, limit))
                return next(answers), limit

            yield generate

        monkeypatch.setattr(analyzer, "_generation_session", generation_session)
        return analyzer, calls, sessions

    return make


def test_valid_response_does_not_trigger_retry(mock_analyzer):
    analyzer, calls, sessions = mock_analyzer(VALID)
    image = Image.new("RGB", (32, 18))
    scene = analyzer.analyze(image)
    assert sessions == [image]
    assert len(calls) == 1
    assert scene.qwen_scene_attempts == [{"raw_response": VALID, "generated_tokens": 640, "max_new_tokens": 640}]


def test_retry_success_saves_both_responses_in_prediction(tmp_path, mock_analyzer):
    analyzer, calls, sessions = mock_analyzer(TRUNCATED, VALID)

    class UncalledGrounder:
        model_id = "mock-grounder"
        revision = None

        def ground(self, image, prompts):
            assert not prompts
            return ()

    screenshot = tmp_path / "scene.png"
    Image.new("RGB", (32, 18)).save(screenshot)
    perceiver = TwoStagePerceiver(analyzer, UncalledGrounder(), RefinementConfig())
    prediction, _ = perceiver.run(screenshot, tmp_path / "prediction")
    output = json.loads(prediction.read_text(encoding="utf-8"))
    assert len(sessions) == 1 and len(calls) == 2
    assert "Use double quotes for every key and string" in calls[1][0]
    assert [limit for _, limit in calls] == [640, 896]
    first, second = output["qwen_scene_attempts"]
    assert first["raw_response"] == TRUNCATED and first["error"]["kind"] == "truncated_json"
    assert second["raw_response"] == VALID and "error" not in second


def test_retry_exhaustion_preserves_raw_responses(mock_analyzer):
    analyzer, calls, sessions = mock_analyzer(MALFORMED, TRUNCATED)
    with pytest.raises(QwenSceneResponseError, match="after 2 attempts") as err:
        analyzer.analyze(Image.new("RGB", (32, 18)))
    attempts = err.value.attempts
    assert len(sessions) == 1 and len(calls) == 2
    assert [attempt["raw_response"] for attempt in attempts] == [MALFORMED, TRUNCATED]
    assert [attempt["error"]["kind"] for attempt in attempts] == ["malformed_json", "truncated_json"]
