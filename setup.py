"""
定倾 — 有质量的注意力引擎

定倾（Dingqing）= 念念的不变之一。念念一定会为某个实体倾斜。

安装:
    pip install -e .

用法:
    from dingqing import DingqingEngine

    dq = DingqingEngine()
    dq.attend("hermes", "user_42", intensity=100)
    kappa = dq.inertia("hermes", "user_42")
    cost = dq.release_cost("hermes", "user_42")
    dq.decay("hermes", "user_42", rounds=10)

理论:
    详见 THEORY.md 和定倾_论文_中文.html
"""

from setuptools import setup, find_packages

setup(
    name="dingqing",
    version="0.1.0",
    description="定倾 — 有质量的注意力引擎",
    long_description=__doc__,
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[],
    extras_require={
        "dev": ["pytest"],
    },
)
