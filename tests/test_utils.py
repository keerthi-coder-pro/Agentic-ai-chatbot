import pytest
from utils import Utility, State

@pytest.fixture
def utility_instance():
    return Utility(geminiapikey="dummy", openweatherapikey="dummy")

def test_decide_weather_or_pdf(utility_instance):
    state = State(messages=[{"role": "user", "content": "Is it raining today?"}], weatherrelated=False)
    new_state = utility_instance.decideWeatherOrPDF(state)
    # Check if output sets weatherrelated to boolean
    assert isinstance(new_state.weatherrelated, bool)

def test_call_weather_api_success(monkeypatch, utility_instance):
    class MockResponse:
        status_code = 200
        def json(self):
            return {"weather": "cloudy"}
        content = '{"weather": "cloudy"}'
    def mock_get(*args, **kwargs):
        return MockResponse()
    monkeypatch.setattr("requests.get", mock_get)
    state = State(messages=[{"role": "user", "content": "weather in Delhi"}], weatherrelated=True)
    updated_state = utility_instance.callWeatherApi(state)
    assert any("assistant" in msg.get("role", "") for msg in updated_state.messages)

def test_fetch_pdf_response(utility_instance):
    state = State(messages=[{"role": "user", "content": "Document content"}], weatherrelated=False)
    updated_state = utility_instance.fetchPDF(state)
    assert any(msg.get("role") == "assistant" for msg in updated_state.messages)
