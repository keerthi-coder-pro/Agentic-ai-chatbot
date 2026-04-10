import pytest
from utils import Utility, State
from dotenv import load_dotenv
import os
from test_utils import test_decide_weather_or_pdf, test_call_weather_api_success, test_fetch_pdf_response

load_dotenv

@pytest.fixture
def utility_instance():
    return Utility(geminiapikey= os.getenv("GEMINI_API_KEY"), openweatherapikey= os.getenv("OPEN_WEATHER_API_KEY"))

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
    state = State(messages=[{"role": "user", "content": "weather in NYC"}], weatherrelated=True)
    updated_state = utility_instance.callWeatherApi(state)
    assert any("assistant" in msg.get("role", "") for msg in updated_state.messages)

def test_fetch_pdf_response(utility_instance):
    state = State(messages=[{"role": "user", "content": "Document content"}], weatherrelated=False)
    updated_state = utility_instance.fetchPDF(state)
    assert any(msg.get("role") == "assistant" for msg in updated_state.messages)
