from __future__ import annotations

import argparse
import os


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--models-config", type=str, default="", help="models.yaml 文件路径或包含 models.yaml 的目录")
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8005")), help="服务端口")
    p.add_argument("--host", type=str, default=os.getenv("HOST", "0.0.0.0"), help="服务监听地址")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.models_config:
        os.environ["MODELS_CONFIG"] = str(args.models_config)

    from service import app
    import uvicorn

    uvicorn.run(app, host=args.host, port=int(args.port), log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
       
