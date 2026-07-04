from src.context import PERSONA, Context
from src.config import settings


def test_personalized_prompt_is_used_in_system_blocks():
    system_text = Context().system_blocks()[0]["text"]
    assert "理組高中生" in system_text
    assert "Runtime conversation rules" in system_text
    assert "「xxx」" not in system_text
    assert f"「{settings.robot_name}」" in system_text
    assert system_text == PERSONA
