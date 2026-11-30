from pathlib import Path
import numpy as np
from astropy.io import fits
from sl_vision.agent import IterativeLensAgent, StrategyConfig


class _MockVisionClient:
    """Offline mock mimicking deepseek-flash evaluator + iterative agent calls."""

    def __init__(self):
        self.calls = 0

    def chat_json(self, system_prompt, user_text, image_paths, max_tokens=2048, max_retries=3):
        self.calls += 1
        assert len(image_paths) == 1 and Path(image_paths[0]).exists()
        usage = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "finish_reason": "stop"}
        # Evaluator calls mention "质检评估专家" in system prompt
        if "质检评估专家" in system_prompt:
            if "第 0 轮" in user_text:
                return (
                    {
                        "foreground_score": 7.0,
                        "arc_recall_score": 6.5,
                        "false_positive_score": 8.0,
                        "boundary_and_label_score": 7.0,
                        "overall_score": 7.1,
                        "needs_more_iteration": True,
                        "issues": ["Missed faint counter-image near (150, 131)"],
                        "suggested_fixes": ["Call add_point_source at (150, 131)"],
                        "summary": "Initial outline needs counter-image extraction.",
                    },
                    usage,
                    "",
                )
            return (
                {
                    "foreground_score": 8.8,
                    "arc_recall_score": 9.0,
                    "false_positive_score": 8.8,
                    "boundary_and_label_score": 8.6,
                    "overall_score": 8.8,
                    "needs_more_iteration": False,
                    "issues": [],
                    "suggested_fixes": [],
                    "summary": "Converged cleanly with arc and counter-image.",
                },
                usage,
                "",
            )
        # Agent call
        return (
            {
                "observation": "Found faint counter-image at (150, 131); adding point source and refitting FG.",
                "actions": [
                    {"tool": "add_point_source", "args": {"x": 150.0, "y": 131.0, "radius_px": 5.0, "kind": "counter_image"}},
                    {"tool": "refit_foreground", "args": {"center_xy": [150.0, 150.0], "mask_existing_detections": True}},
                ],
                "stop": False,
            },
            usage,
            "",
        )


def test_iterative_agent_loop_offline(tmp_path: Path):
    sample_dir = tmp_path / "MOCK_LENS"
    sample_dir.mkdir()
    yy, xx = np.indices((300, 300))
    r = np.hypot(xx - 150.0, yy - 150.0)
    theta = np.arctan2(yy - 150.0, xx - 150.0)
    data = (
        35.0 * np.exp(-0.5 * (r / 7.0) ** 2)
        + 8.0 * np.exp(-0.5 * ((r - 22.0) / 1.5) ** 2) * np.exp(-0.5 * ((theta - 1.5) / 0.45) ** 2)
        + 5.5 * np.exp(-0.5 * ((xx - 150.0) ** 2 + (yy - 131.0) ** 2) / 3.0)
        + np.random.default_rng(7).normal(0.0, 0.25, size=(300, 300))
    )
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(data, name="VIS_FLUX"),
        fits.ImageHDU(np.full((300, 300), 0.25), name="VIS_RMS"),
    ]).writeto(sample_dir / "MOCK_LENS.fits")

    client = _MockVisionClient()
    agent = IterativeLensAgent(client, config=StrategyConfig(version="test_v1", max_iterations=3, stop_score_threshold=8.5))
    res = agent.run_sample(sample_dir, category="A", out_dir=tmp_path / "out")

    assert res["num_iterations"] == 2
    assert res["initial_overall_score"] == 7.1
    assert res["best_overall_score"] == 8.8
    assert res["score_gain"] == 1.7
    assert res["grading"]["pred_grade"] in ("A", "B", "C")
    assert Path(res["final_outline_path"]).exists()
    assert (tmp_path / "out" / "eval_0.json").exists()
    assert (tmp_path / "out" / "eval_1.json").exists()
    assert (tmp_path / "out" / "result.json").exists()


def test_llm_markdown_report_generator(tmp_path: Path):
    from types import SimpleNamespace
    from sl_vision.reporter import generate_llm_markdown_report

    class _FakeReportClient:
        model = "mock-deepseek"

        class client:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        md = "# 强引力透镜自主迭代圈选与 A/B/C 分级实验报告\n\n" + ("测试报告正文内容。" * 30)
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=md))])

    summary = {
        "split": "train",
        "strategy": "v10",
        "total_samples": 2,
        "succeeded": 2,
        "failed": 0,
        "mean_initial_overall": 6.5,
        "mean_best_overall": 7.8,
        "mean_score_gain": 1.3,
        "grading_metrics": {"accuracy": 0.5, "macro_f1": 0.5, "catastrophic_A_C_flips": 0},
        "samples": [{"sample_id": "S1", "category": "A", "best_overall": 8.0, "pred_grade": "A", "scorecard_total": 85.0}],
    }
    out = generate_llm_markdown_report(_FakeReportClient(), summary, tmp_path / "final_llm_report.md")
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "强引力透镜" in text and len(text) >= 200
