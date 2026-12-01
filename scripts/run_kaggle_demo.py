"""Helper script to launch Databricks MLflow logging and public Streamlit UI via ngrok on Kaggle."""

import os
import subprocess
import time
from pyngrok import ngrok
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import get_config


def load_kaggle_secrets() -> None:
    """Load Databricks and ngrok credentials from Kaggle Secrets if running inside Kaggle."""
    try:
        from kaggle_secrets import UserSecretsClient

        secrets = UserSecretsClient()
        for key in ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "NGROK_AUTHTOKEN"]:
            try:
                val = secrets.get_secret(key)
                if val:
                    os.environ[key] = val
            except Exception:
                pass
    except ImportError:
        pass


def main() -> None:
    load_kaggle_secrets()
    cfg = get_config()
    print(f"[MLOps] Active MLflow Tracking URI: {cfg.mlflow_tracking_uri}")
    print(f"[MLOps] Active Experiment: {cfg.mlflow_experiment_name}")

    ngrok_token = os.getenv("NGROK_AUTHTOKEN")
    if not ngrok_token:
        raise RuntimeError(
            "NGROK_AUTHTOKEN is not set. Add it to Kaggle Secrets or environment variables."
        )

    ngrok.set_auth_token(ngrok_token)
    ngrok.kill()

    port = cfg.streamlit_port
    proc = subprocess.Popen(
        [
            "streamlit",
            "run",
            "app.py",
            f"--server.port={port}",
            "--server.address=0.0.0.0",
            "--server.headless=true",
        ]
    )
    time.sleep(3)
    tunnel = ngrok.connect(port)
    print(f"\n>>> Live Streamlit Edge Dashboard URL: {tunnel.public_url} <<<\n")

    try:
        proc.wait()
    except KeyboardInterrupt:
        ngrok.kill()
        proc.terminate()


if __name__ == "__main__":
    main()