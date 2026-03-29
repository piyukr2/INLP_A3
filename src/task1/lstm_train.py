from src.task1.train import run_task


def main(config_path: str, mode: str, **kwargs) -> None:
    run_task(config_path=config_path, mode=mode, model_type="lstm")
